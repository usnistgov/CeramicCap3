
from PyQt5.QtCore import (
    QObject,
    pyqtSignal,
    pyqtSlot)

import time
import threading
import numpy as np
import pyvisa
import CustomData
import datetime
import os


SG1_ADDR = 'USB0::0x0957::0x2C07::MY57801011::0::INSTR'
DVM_ADDR = 'USB0::0x2A8D::0x8601::MY59000912::0::INSTR'

_DBG_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'meas_debug.log')
_DBG_ENABLED = True


def _dbg(msg):
    """Append a timestamped diagnostic line to meas_debug.log (best-effort, never raises)."""
    if not _DBG_ENABLED:
        return
    try:
        with open(_DBG_LOG, 'a') as f:
            f.write(f'{datetime.datetime.now().strftime("%H:%M:%S.%f")} {msg}\n')
    except Exception:
        pass


def reset_instruments():
    """Reset signal generator and scanner at startup, then enable both SG outputs."""
    rm = pyvisa.ResourceManager()
    try:
        sg1 = rm.open_resource(SG1_ADDR)
        sg1.timeout = 15000
        sg1.write('*RST')
        sg1.query('*OPC?')
        sg1.write('OUTP1 ON')
        sg1.write('OUTP2 ON')
        sg1.close()
    except Exception:
        pass
    try:
        dvm = rm.open_resource(DVM_ADDR)
        dvm.timeout = 15000
        dvm.write('*RST')
        dvm.query('*OPC?')
        dvm.close()
    except Exception:
        pass
    rm.close()


def open_instruments():
    """Open and return (rm, sg1, dvm) for a measurement sweep."""
    rm = pyvisa.ResourceManager()
    sg1 = rm.open_resource(SG1_ADDR)
    sg1.timeout = 25000
    dvm = rm.open_resource(DVM_ADDR)
    dvm.timeout = 25000
    return rm, sg1, dvm


def close_instruments(rm, sg1, dvm):
    """Close sweep instruments; swallows errors so the caller is never blocked."""
    for res in (sg1, dvm):
        try:
            res.close()
        except Exception:
            pass
    try:
        rm.close()
    except Exception:
        pass


class Meas(QObject):
    finished = pyqtSignal()
    dataReady = pyqtSignal(CustomData.NPoints)
    dataSetReady = pyqtSignal(CustomData.ThreeChannels)
    logMessage = pyqtSignal(str)

    def __init__(self, mutex, NDpts, rawdatadir=r'c:\RAWDATA', saverawdata=False, fsamp=800000, nsamp=80000, chunk_periods=0, max_nhars=10, switch_normal=True, fit_cache=None, alpha=1.0, sg1=None, dvm=None, rm=None, initial_relay_position=None, sat_threshold=10.0, condition_relay=False):
        self.bdraw = rawdatadir
        self.saverawdata = saverawdata
        self.chunk_periods = chunk_periods
        self.Nhars = max_nhars
        self.alpha = alpha
        self.sat_threshold = sat_threshold
        self.condition_relay = condition_relay
        super().__init__()
        self.NDpts = NDpts
        self.Npts = NDpts
        self.mutex = mutex
        self.isidle = True
        self._stop = False
        self._stop_event = threading.Event()
        self._relay_position = initial_relay_position  # None = unknown, True/False = known state
        self.runt = time.time()
        self.fsig = 1000
        self.fsamp = fsamp
        self.nsamp = nsamp
        self.V1_setpoints = None
        self.switch_normal = switch_normal
        self.initial_fit_cache = fit_cache if fit_cache is not None else {}
        if sg1 is not None and dvm is not None:
            # Caller owns the connection; Meas must not close it.
            self._owns_instruments = False
            self.rm  = rm
            self.sg1 = sg1
            self.dvm = dvm
        else:
            self._owns_instruments = True
            self.rm  = pyvisa.ResourceManager()
            self.sg1 = self.rm.open_resource(SG1_ADDR)
            self.dvm = self.rm.open_resource(DVM_ADDR)
        self.precmd()


    def _dvmwrite(self, cmd):
        """dvm.write wrapped with before/after diagnostic logging (see _DBG_ENABLED)."""
        _dbg(f'dvm.write: {cmd} ...')
        self.dvm.write(cmd)
        _dbg(f'dvm.write: {cmd} done')

    def _sg1write(self, cmd):
        """sg1.write wrapped with before/after diagnostic logging (see _DBG_ENABLED)."""
        _dbg(f'sg1.write: {cmd} ...')
        self.sg1.write(cmd)
        _dbg(f'sg1.write: {cmd} done')

    def switch(self, switch_normal=True, force=False):
        self.switch_normal = switch_normal
        if not force and switch_normal == self._relay_position:
            return False  # relay already in the right position — skip click and settle wait
        s1='(@316,338)' #row1=col6, row3=col8
        s2='(@336,318)' #row2=col6, row1=col8
        if self.switch_normal:
            self._dvmwrite('ROUT:OPEN '+s1)  # row1 open col8 row4 open col 1
            self._dvmwrite('ROUT:CLOS '+s2)  # row1 clse col1 row4 close col 8
#            self.dvm.write('ROUT:OPEN (@218,241)')  # row1 open col8 row4 open col 1
 #           self.dvm.write('ROUT:CLOS (@211,248)')  # row1 clse col1 row4 close col 8
            closed_ch = s2
        else:
            self._dvmwrite('ROUT:OPEN '+s2)  # row1 open col1 row4 open col 8
            self._dvmwrite('ROUT:CLOS '+s1)  # row1 clse col8 row4 close col 1
#            self.dvm.write('ROUT:OPEN (@211,248)')  # row1 open col1 row4 open col 8
#            self.dvm.write('ROUT:CLOS (@218,241)')  # row1 clse col8 row4 close col 1
            closed_ch = s1
        self._relay_position = switch_normal
        self._verify_relay_closed(closed_ch)
        return True  # physical switch happened

    def _verify_relay_closed(self, closed_ch):
        """Best-effort closed-loop confirmation that the commanded relay actually closed.
        Not all firmware/configurations support ROUT:CLOS? the same way, so this is
        advisory only: a mismatch or a failed query is logged, never raised, and never
        blocks the measurement.
        """
        try:
            resp = self.dvm.query(f'ROUT:CLOS? {closed_ch}').strip()
            vals = [v for v in resp.replace(',', ' ').split() if v]
            if not vals or not all(v in ('1', '+1') for v in vals):
                self.logMessage.emit(f'WARNING: matrix switch readback mismatch for {closed_ch}: {resp!r}')
                _dbg(f'_verify_relay_closed: mismatch for {closed_ch}: {resp!r}')
            else:
                _dbg(f'_verify_relay_closed: confirmed closed for {closed_ch}: {resp!r}')
        except Exception as e:
            _dbg(f'_verify_relay_closed: readback query failed ({type(e).__name__}: {e}) — continuing without confirmation')

    def configure_range(self):
        """Set all four digitizer channels to the same range based on V2 amplitude at DAQ.
        Returns the range in volts (0.3 or 3).
        """
        self._dvmwrite('FORM3 REAL')
        self._dvmwrite('ACQ3:VOLT 0.3,SEND,DC,TIME,(@101,102,103,104)')   # V3, V4: 300 mV range s
        self._dvmwrite('ACQ3:VOLT 18,SEND,DC,TIME,(@201,202,203,204)')  # V1, V2: large signal
        self._dvmwrite('SAMP3:RATE MAX ,(@101,102,103,104,201,202,203,204)')
        self._dvmwrite('SAMP3:COUN {0},(@101,102,103,104,201,202,203,204)'.format(80000))
        self._dvmwrite('TRIG3:SOUR BUS,(@101,102,103,104,201,202,203,204)')


    def precmd(self):
        self._sg1write('UNIT:ANGL DEG')
        self._sg1write('VOLT:UNIT VPP')
        self._sg1write('VOLT:OFFS 0')
        self._sg1write('SOUR1:FUNC SIN')
        self._sg1write('SOUR2:FUNC SIN')
        self.dvm.timeout = 25000

        self.configure_range()

        #self.dvm.write('ACQ3:VOLT 3,DIFF,AC,TIME,(@101:102)')   # V1, V2: large signals
        #self.dvm.write('ACQ3:VOLT 3,DIFF,AC,TIME,(@103:104)')  # V3, V4: 300 mV range
        #self.dvm.write('SAMP3:RATE {0:8.2f},(@101:104)'.format(self.fsamp))
        #self.dvm.write('SAMP3:COUN {0},(@101:104)'.format(self.nsamp))
        #self.dvm.write('TRIG3:SOUR BUS,(@101:104)')

    def write1dbg(self, ostr, debug=False):
        self._sg1write(ostr)
        if debug:
            print(ostr)
        time.sleep(0.001)

    def storeV(self, V1c, V2c, dV1, fsig):
        if self.isidle:
            self.V1c = V1c   # small modulated center
            self.V2c = V2c   # large constant
            self.dV1 = dV1   # modulation radius for V1
            self.fsig = fsig

    def storeV1pts(self, V1pts):
        if self.isidle:
            self.V1_setpoints = np.asarray(V1pts, dtype=complex)

    def prepForMeas(self):
        if self.co == 0:
            self.logMessage.emit("V1= {0:8.3f}  V2={1:8.3f} dV1={2:8.3f}  f={3:5.1f} kHz".format(
                self.V1c, self.V2c, self.dV1, self.fsig/1000))
        if self.V1_setpoints is not None:
            self.V1 = self.V1_setpoints[self.co]
        else:
            ang = self.co/self.NDpts*2*np.pi
            a = self.dV1*0.8
            b = self.dV1*1.2
            theta = 30/180*np.pi
            self.V1 = self.V1c + np.exp(1j*theta)*(a*np.cos(ang)+1j*b*np.sin(ang))
        self.V2 = self.V2c   # V2 is the large constant voltage
        V1amp = np.abs(self.V1)
        V2amp = np.abs(self.V2)
        if V2amp >= 10.0:
            self.logMessage.emit("Error V2>10 V -- rescaling")
            self.V2 = 9/np.abs(self.V2)*self.V2
            V2amp = np.abs(self.V2)
        elif V1amp > 10.0:
            self.logMessage.emit("Error V1>10 V -- rescaling")
            self.V1 = 9.9/np.abs(self.V1)*self.V1
            V1amp = np.abs(self.V1)
        V1phase = np.angle(self.V1)/np.pi*180
        V2phase = np.angle(self.V2)/np.pi*180
        self.write1dbg('SOUR1:VOLT {0:8.4f}'.format(V1amp))
        self.write1dbg('SOUR2:VOLT {0:8.4f}'.format(V2amp))
        self.write1dbg('SOUR1:FREQ {0:8.4f}'.format(self.fsig))
        self.write1dbg('SOUR2:FREQ {0:8.4f}'.format(self.fsig))
        self.write1dbg('PHAS:SYNC')
        self.write1dbg('SOUR1:PHASE {0:8.4f}'.format(V1phase))
        self.write1dbg('SOUR2:PHASE {0:8.4f}'.format(V2phase))

 
        ch1amp   = float(self.sg1.query('SOUR1:VOLT?'))
        ch1phase = float(self.sg1.query('SOUR1:PHASE?'))
        ch2amp   = float(self.sg1.query('SOUR2:VOLT?'))
        ch2phase = float(self.sg1.query('SOUR2:PHASE?'))
 
        self.V1rb = ch1amp * np.exp(1j*ch1phase/180*np.pi)  # V1 on SOUR1
        self.V2rb = ch2amp * np.exp(1j*ch2phase/180*np.pi)  # V2 on SOUR2
        ret = self.sg1.query('SYSTem:ERRor?')
        retval = int(ret.split(',')[0])
        if retval != 0:
            self.logMessage.emit(f'Error: {ret}')

    def sendtrig(self):
        self._dvmwrite('INIT3 (@102,104,201,204)') #
        self._dvmwrite('*TRG')

       
    @pyqtSlot()
    def start(self):
        self._stop = False
        self._stop_event.clear()
        self.isidle = False
        _dbg('start: entered')
        try:
            if self.condition_relay:
                # One-time, more aggressive conditioning burst at the very start of a run:
                # many rapid open/close cycles to try to mechanically wipe/dislodge whatever
                # is degrading the contact, before settling into the lighter per-cycle
                # exercise below. Short (0.15 s) pauses here since this is just mechanical
                # wiping, not aiming for full electrical settling on every intermediate flip.
                _dbg('start: conditioning relay with rapid flips before first acquisition')
                target_position = self.switch_normal
                n_condition = 15
                for i in range(n_condition):
                    pos = target_position if i % 2 == 1 else not target_position
                    self.switch(pos, force=True)
                    self._stop_event.wait(0.15)
                    if self._stop:
                        return
                self.switch(target_position, force=True)
                self._stop_event.wait(1.0)
                self.condition_relay = False
                _dbg(f'start: relay conditioning done ({n_condition} flips)')
                if self._stop:
                    return

            # Exercise the matrix switch before every acquisition: flip to the
            # opposite position, settle 1 s, then flip (back) to the position
            # we actually want and settle 1 s again. The extra forced actuation
            # wipes the contacts each time, which helps against a marginal/
            # oxidized relay contact (remote mitigation while the hardware
            # itself isn't reachable) — this runs regardless of whether the
            # target position is the same as last time.
            _dbg('start: exercising relay (forced flip to opposite position)')
            target_position = self.switch_normal   # switch() overwrites self.switch_normal, so capture the real target first
            self.switch(not target_position, force=True)
            self._stop_event.wait(1.0)
            # Always restore the relay to the real target before honoring a stop
            # request — a Stop landing mid-exercise must never leave the matrix
            # switch parked in the opposite (wrong) position.
            self.switch(target_position, force=True)
            _dbg('start: switch() forced to target position')
            _dbg('start: waiting 1.0s for relay settle')
            self._stop_event.wait(1.0)      # relay settle time
            if self._stop:
                return
            _dbg('start: creating NPoints')
            self.rawN = CustomData.NPoints(self.fsig, self.fsamp, Nhars=self.Nhars,
                                           N=self.Npts, chunk_periods=self.chunk_periods,
                                           fit_cache=self.initial_fit_cache,
                                           alpha=self.alpha, sat_threshold=self.sat_threshold)
            _dbg('start: entering acquisition loop')
            for self.co in range(self.Npts):
                if self._stop:
                    break
                _dbg(f'start: co={self.co} prepForMeas')
                self.prepForMeas()
                if self._stop:          # stop pressed during SG setup — skip this point
                    break
                self.sendtrig()
                acq_time = self.nsamp / self.fsamp
                _dbg(f'start: co={self.co} waiting {acq_time + 0.5:.2f}s for acquisition')
                self._stop_event.wait(acq_time + 0.5)  # interruptible; +0.5 s margin for trigger latency
                try:
                    _dbg(f'start: co={self.co} getvals')
                    self.getvals()
                except Exception as e:
                    self.logMessage.emit(f"Point {self.co} failed ({type(e).__name__}: {e}) — discarding set")
                if self._stop:
                    break
            if not self._stop and self.rawN.is_complete:
                _dbg('start: calc + dataReady')
                self.rawN.calc()
                self.dataReady.emit(self.rawN)
            elif not self._stop:
                self.logMessage.emit(
                    f'set incomplete: {self.rawN._n_filled}/{self.rawN.N} pts acquired — skipping')
        except Exception as e:
            _dbg(f'start: exception {type(e).__name__}: {e}')
            self.logMessage.emit(f'Meas fatal error: {type(e).__name__}: {e}')
        finally:
            _dbg('start: finished.emit')
            self.isidle = True
            self.finished.emit()
        if self._owns_instruments:
            for res in (self.sg1, self.dvm):
                try:
                    res.close()
                except Exception:
                    pass
            try:
                self.rm.close()
            except Exception:
                pass

    @pyqtSlot()
    def stop(self):
        self._stop = True
        self._stop_event.set()  # wake the wait() immediately; ABOR sent by the worker

    def _fetch(self, chan):
        """Fetch one digitizer channel; logs if the transfer takes unexpectedly long."""
        _dbg(f'_fetch: FETCH3? (@{chan}) start')
        t0 = time.time()
        data = self.dvm.query_binary_values(f'FETCH3? (@{chan})', datatype='f', is_big_endian=True)
        dt = time.time() - t0
        _dbg(f'_fetch: FETCH3? (@{chan}) done ({dt:.2f}s, {len(data)} pts)')
        if dt > 2.0:
            self.logMessage.emit(f'  FETCH @{chan} slow: {dt:.2f}s')
        return data

    def getvals(self):
        if self.switch_normal:
            ch1 = self._fetch(204)
            ch2 = self._fetch(201)
        else:
            ch1 = self._fetch(201)
            ch2 = self._fetch(204)
        ch3 = self._fetch(102)
        ch4 = self._fetch(104)

        if self.saverawdata:
            now = datetime.datetime.now()
            timestamp = now.strftime("%Y%m%d_%H%M%S")
            bd = os.path.join(self.bdraw, now.strftime("%Y"), now.strftime("%m"), now.strftime("%d"))
            os.makedirs(bd, exist_ok=True)
            fn = os.path.join(bd, f"ceramic_raw_{timestamp}.npz")
            np.savez_compressed(fn, ch1=ch1, ch2=ch2, ch3=ch3, ch4=ch4)
        self.rawN.setPoint(self.co, ch1, ch2, ch3, self.V1rb, self.V2rb, time.time(), ch4=ch4)
        self.dataSetReady.emit(self.rawN.Data[self.co])

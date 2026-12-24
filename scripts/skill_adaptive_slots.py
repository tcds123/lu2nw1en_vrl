"""Adaptive slots for normal research calls; never replays an HTTP attempt."""
from collections import deque
import threading
import time


class Slots:
    def __init__(self,ceiling,emit=print):
        self.ceiling=self.limit=ceiling;self.emit=emit;self.active=0;self.until=0.;self.good=0
        self.cv=threading.Condition();self.events=deque(maxlen=32);self.total=0;self.started=time.monotonic()

    def __enter__(self):
        with self.cv:
            while self.active>=self.limit or time.monotonic()<self.until:
                self.cv.wait(max(.1,min(30,self.until-time.monotonic())) if time.monotonic()<self.until else None)
            self.active+=1

    def __exit__(self,*exc):
        with self.cv:self.active-=1;self.cv.notify_all()

    def wrap(self,send):
        def run(key,req):
            t=time.monotonic(); rr=send(key,req); elapsed=time.monotonic()-t
            err=rr.get('infra') or ''; status=err.split()[-1] if err.startswith('HTTP ') else ''
            throttled=status=='429'; abnormal=throttled or status.startswith('5') or err in ('transport','timeout')
            with self.cv:
                self.total+=1;self.events.append((elapsed,err,abnormal));self.good=self.good+1 if not err else 0
                if abnormal and (throttled or sum(z[2] for z in list(self.events)[-4:])>=2):
                    self.limit=max(1,self.limit//2);self.until=max(self.until,time.monotonic()+(60 if throttled else 30));self.cv.notify_all()
                elif self.good>=24 and self.limit<self.ceiling:
                    self.good=0;self.limit+=1;self.cv.notify_all()
                if abnormal or self.total==1 or self.total%32==0:
                    self.emit({'model_slots':self.limit,'in_transport_or_ledger':self.active,'n_receipts':self.total,
                               'receipt_per_min':round(60*self.total/max(1,time.monotonic()-self.started),2),
                               'recent_latency_s':round(sum(x[0] for x in self.events)/len(self.events),2),'last_infra':err})
            return rr
        return run

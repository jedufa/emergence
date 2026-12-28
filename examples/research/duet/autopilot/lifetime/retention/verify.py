"""Verify every saved result, compiling both native arithmetic checks."""
import json
from . import first, mechanism, run


def verify():
    for name, make in (('results',run.run),('first',first.generate),('mechanism',mechanism.generate)):
        payload = (json.dumps(make(),sort_keys=True,indent=2)+'\n').encode()
        run.check(payload == (run.HERE/(name+'.json')).read_bytes(),name+' drift')
        print(name, "verified", flush=True)


if __name__ == "__main__":
    verify()

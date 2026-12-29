"""Cross bit 90 with bit 67 in a full population on new future IDs."""
import argparse
from pathlib import Path
from ... import generate as old

START=58000000
HERE=Path(__file__).resolve().parent
FIELDS=[x.replace('gain_site','b_loss_site').replace('resident_gain','resident_b_loss')
        for x in old.FIELDS]


def driver(alt=False):
    # Variant 1 changes the B loss. Variant 2 changes blank retention.
    result=old.driver(alt)
    for before,after in [
        ('address=bit?100:67','address=bit?67:90'),
        ('table.code[address/3]==0','table.code[address/3]==(bit?0:4)'),
        ('table.code[address/3]==2','table.code[address/3]==(bit?2:5)'),
        ('u==4 && cue==-1 && net>0','u==3 && cue==1 && net<=0')]:
        result=old.g.edit(result,before,after)
    return result


def run(folder,**settings):
    old.run(folder,build=driver,start=START,fields=FIELDS,**settings)
    if (folder/'population.csv').read_bytes()!=(old.HERE/'ledger/population.csv').read_bytes():
        raise ValueError('starting population differs')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    a.add_argument('--cross',action='store_true')
    a.add_argument('--jobs',type=int,default=2)
    run(**vars(a.parse_args()))

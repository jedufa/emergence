import argparse,json,sys
from pathlib import Path
from .contract import ACTIONS,load,lookup,decode,create,estimate,history,brief

def main():
    p=argparse.ArgumentParser(description='Read a case, draft a decision and validate its comparison. No launches.')
    p.add_argument('--book',type=Path)
    cmd=p.add_subparsers(dest='command',required=True)
    inbox=cmd.add_parser('inbox')
    inbox.add_argument('--limit',type=int,default=3)
    show=cmd.add_parser('show')
    show.add_argument('case')
    draft=cmd.add_parser('draft')
    draft.add_argument('case')
    draft.add_argument('action',choices=ACTIONS)
    draft.add_argument('--note',required=True)
    draft.add_argument('--groups',type=int,default=0)
    draft.add_argument('--after')
    for k in ('check','record','history'):
        c=cmd.add_parser(k)
        if k!='history': c.add_argument('file',type=Path)
        if k!='check': c.add_argument('directory',type=Path)
    a=p.parse_args()
    book=load(a.book) if a.book else load()
    if a.command=='inbox': obj=brief(book,a.limit)
    elif a.command=='show': obj=dict(revision=book['revision'],evidence=lookup(book,a.case))
    elif a.command=='draft':
        obj=create(book,a.case,a.action,a.note,a.groups,a.after)
        estimate(book,obj)
    elif a.command=='history': obj=history(book,a.directory)
    else:
        if a.file.stat().st_size>32768: raise ValueError('review file too large')
        review=decode(a.file.read_bytes())
        obj=estimate(book,review) if a.command=='check' else history(book,a.directory,review)
    print(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,TypeError) as e:
        print('Review rejected.',e,file=sys.stderr)
        sys.exit(2)

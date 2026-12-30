"""Matched D2 timing replays on disjoint, independently assigned origin pairs."""
from concurrent.futures import ThreadPoolExecutor

from ...records import integer, require
from ..d2.replay import CASE
from .analysis import summarize
from .source import PANELS, compiled, recipient, replay


PUBLISHED = {
    'primary': '3544d061bfd9f89d0ab0388f1fba0ed16e835c6d5b86dbb80ab88cf23c45968a',
    'repeat': 'f59239e225aae0d30bccce44ec7a5895a7e32eae911fe56046a539ecd5ceaba5',
}


def build(panel=None, donor=None, workers=1, details=False):
    """Return a single-pair audit or one complete panel. Never fill gaps with zeroes."""
    integer(workers, 1, 2)
    require(type(details) is bool, 'details must be boolean')
    if panel is None:
        donor = CASE if donor is None else donor
        recipient(donor)
        donors = [donor]
    else:
        require(donor is None and panel in PANELS, 'choose one frozen panel or a donor')
        donors = PANELS[panel]
    try:
        with compiled() as driver, ThreadPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(lambda d: replay(driver, d), donors))
        result = summarize(pairs, panel, details)
        if panel:
            require(result['pairs_sha256'] == PUBLISHED[panel], 'timing panel mismatch')
        return result
    except ValueError as exc:
        return dict(status='UNKNOWN', panel=panel, assigned=len(donors), detail=str(exc))

"""Reject invalid decision times, duplicate rows and substituted identities."""
import pytest

from examples.research.duet.experience.prospective import childless, verify


def test_bad_event_records(tmp_path):
    path = tmp_path/"events.csv"
    for text in (
        "carrier,intact,32433,50,30,0,0,29",
        "carrier,first,32434,50,31,0,0,30",
        "population,32436,511,510",
        "population,32437,511,510\npopulation,32438,511,510",
        "other,choice,32437,1,1,4,30,0,0,4,29,100,2,1,4,30,5,4,4,33,100",
        "other,choice,32437,1,1,4,30,0,0,4,29,100,1,1,5,30,5,4,5,33,100",
    ):
        path.write_text(text+"\n")
        with pytest.raises(ValueError, match="invalid choice|impossible first|unmatched third"):
            childless.validate(path, [(childless.SEED, {})])


def test_summary_matching(tmp_path):
    path = tmp_path/"table.csv"
    path.write_text("index,count\n1,0\n")
    verify.check_table(path, [{"index": 1, "count": 0}])
    with pytest.raises(ValueError, match="disagrees"):
        verify.check_table(path, [{"index": 1, "count": 1}])

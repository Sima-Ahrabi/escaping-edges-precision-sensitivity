"""Checks of the log reader and the split."""
import gzip

from etcprecision import logs

XES = """<?xml version="1.0" encoding="UTF-8"?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <global scope="event"><string key="concept:name" value="UNKNOWN"/></global>
  <string key="concept:name" value="small log"/>
  <trace>
    <string key="concept:name" value="case 1"/>
    <event>
      <string key="org:resource" value="r"/>
      <string key="concept:name" value="register, check"/>
    </event>
    <event><string key="concept:name" value="pay"/></event>
  </trace>
  <trace>
    <string key="concept:name" value="case 2"/>
    <event><string key="concept:name" value="register, check"/></event>
  </trace>
</log>
"""


def test_read_xes(tmp_path):
    path = tmp_path / "log.xes.gz"
    path.write_bytes(gzip.compress(XES.encode("utf-8")))
    case_ids, traces = logs.read_xes(path)
    assert case_ids == ["case 1", "case 2"]
    assert traces == [("register, check", "pay"), ("register, check",)]


def test_split():
    training, evaluation = logs.split_positions(7)
    assert len(training) == 3 and len(evaluation) == 4
    assert sorted(training + evaluation) == list(range(7))


def test_prefixes():
    log = [("A", "B", "C"), ("A", "B")]
    assert logs.distinct_prefixes(log) == [("A",), ("A", "B")]
    assert logs.shorten(log, 1) == [("A",), ("A",)]

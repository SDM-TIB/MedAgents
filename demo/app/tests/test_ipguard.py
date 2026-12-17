import sys, time, ipaddress
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime'))
import ipguard


class Headers(dict):
    def getlist(self,key):
        return self.get(key,[])


def test_tunnel_headers():
    h=Headers({'x-forwarded-proto':'https','cf-ray':'test','cf-connecting-ip':['1.1.1.1']})
    assert str(ipguard.visitor(h))=='1.1.1.1'
    for k in h:
        assert ipguard.visitor(Headers({i:v for i,v in h.items() if i!=k})) is None
    for v in [['bad'],['1.1.1.1','2.2.2.2'],['2a06:98c0:3600::103']]:
        assert ipguard.visitor(Headers({**h,'cf-connecting-ip':v})) is None


def test_window():
    limits=ipguard.Limits()
    for i in range(6):
        assert limits.admit('one',6,3600,i)
    assert not limits.admit('one',6,3600,3599)
    assert limits.admit('other',6,3600,3599)
    assert limits.admit('one',6,3600,3600)

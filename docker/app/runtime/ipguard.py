"""Public reviewer demo. No client address is sent to any reputation provider."""
import ipaddress
import json
import os
import time
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

SOURCES = {
    'v4': 'https://www.spamhaus.org/drop/drop_v4.json',
    'v6': 'https://www.spamhaus.org/drop/drop_v6.json',
    'ipsum': 'https://raw.githubusercontent.com/stamparm/ipsum/master/levels/3.txt',
}
MAX_AGE = 48 * 3600


def fetch():
    feeds = {}
    for key, url in SOURCES.items():
        with urllib.request.urlopen(url, timeout=15) as result:
            data = result.read(4_000_001)
            if len(data) > 4_000_000:
                raise ValueError('Feed exceeds expected size')
            feeds[key] = data.decode().splitlines()
    return {'feeds': feeds, 'updated': time.time()}


class Blocklist:
    def __init__(self, snapshot):
        self.updated = snapshot['updated']
        self.networks = {4: defaultdict(set), 6: defaultdict(set)}
        for family in (4, 6):
            rows = [json.loads(line) for line in snapshot['feeds'][f'v{family}']]
            meta = rows.pop()
            if meta['records'] != len(rows) or len(rows) < 20:
                raise ValueError('Incomplete DROP list')
            for row in rows:
                net = ipaddress.ip_network(row['cidr'])
                if net.version != family or net.prefixlen < 8:
                    raise ValueError('Invalid network')
                self.networks[family][int(net.netmask)].add(int(net.network_address))
        self.ips = {ipaddress.ip_address(line.strip()) for line in snapshot['feeds']['ipsum']
                    if line.strip() and not line.startswith('#')}
        if len(self.ips) < 1000:
            raise ValueError('Incomplete IPsum list')

    def allowed(self, address):
        if not address.is_global or address.is_multicast or address.is_reserved:
            return False
        return address not in self.ips and not any(
            int(address) & mask in blocks for mask, blocks in self.networks[address.version].items())


def visitor(headers):
    # Only for the loopback-bound origin behind this Cloudflare Tunnel.
    values = headers.getlist('cf-connecting-ip')
    if len(values) != 1 or not headers.get('cf-ray') or headers.get('cf-worker') not in (None, 'trycloudflare.com'):
        return None
    if '%' in values[0] or headers.get('x-forwarded-proto') != 'https':
        return None
    try:
        ip = ipaddress.ip_address(values[0])
    except ValueError:
        return None
    if str(ip) == '2a06:98c0:3600::103':
        return None
    return getattr(ip, 'ipv4_mapped', None) or ip


def refresh(path):
    snapshot = fetch()
    rules = Blocklist(snapshot)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(snapshot))
    os.replace(tmp, path)
    return rules


class Limits:
    """Sliding windows shared by all sessions from one address or IPv6 /64."""
    def __init__(self):
        self.buckets = {}

    def admit(self, key, limit, period, now=None):
        now = time.monotonic() if now is None else now
        if key not in self.buckets and len(self.buckets) >= 10000:
            self.buckets = {k:v for k,v in self.buckets.items() if v and v[-1] > now}
            if len(self.buckets) >= 10000:
                return False
        queue = self.buckets.setdefault(key, deque())
        while queue and queue[0] <= now:
            queue.popleft()
        if len(queue) >= limit:
            return False
        queue.append(now + period)
        return True


if __name__ == '__main__':
    import sys
    refresh(Path(sys.argv[1]))

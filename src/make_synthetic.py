"""Generate tiny synthetic logs so the whole pipeline can be exercised offline
(no downloads). This is ONLY for smoke-testing the code path; replace with the
real Loghub datasets for actual results.

Usage:
    python -m src.make_synthetic
"""
import random
import config as C

random.seed(C.SEED)

NORMAL_TEMPLATES = [
    "Receiving block {} src: /10.0.0.{} dest: /10.0.0.{}",
    "PacketResponder {} for block {} terminating",
    "Received block {} of size {} from /10.0.0.{}",
    "BLOCK* NameSystem.addStoredBlock: blockMap updated {}",
    "Verification succeeded for {}",
]
ANOMALY_TEMPLATES = [
    "Exception in receiveBlock for block {} java.io.IOException",
    "writeBlock {} received exception java.net.SocketTimeoutException",
    "PendingReplicationMonitor timed out block {}",
]


def _blk():
    return f"blk_{random.randint(-2**31, 2**31)}"


def make_hdfs(n_lines=20000):
    """HDFS-style: block ids in lines, session labels in anomaly_label.csv."""
    blocks = [_blk() for _ in range(400)]
    anomalous = set(random.sample(blocks, k=int(0.1 * len(blocks))))
    log = C.RAW / "HDFS.log"
    with open(log, "w") as f:
        for _ in range(n_lines):
            b = random.choice(blocks)
            pool = ANOMALY_TEMPLATES if (b in anomalous and random.random() < 0.5) else NORMAL_TEMPLATES
            tmpl = random.choice(pool)
            msg = tmpl.format(b, random.randint(1, 254), random.randint(1, 254))
            f.write(f"081109 203518 143 INFO dfs.DataNode: {msg}\n")
    with open(C.RAW / "anomaly_label.csv", "w") as f:
        f.write("BlockId,Label\n")
        for b in blocks:
            f.write(f"{b},{'Anomaly' if b in anomalous else 'Normal'}\n")
    print(f"wrote {log} ({n_lines} lines) and anomaly_label.csv "
          f"({len(anomalous)}/{len(blocks)} anomalous blocks)")


def make_inline(name, fname, n_lines=20000, anomaly_rate=0.05):
    """BGL/Thunderbird-style: first token is the alert tag ('-' == normal)."""
    log = C.RAW / fname
    with open(log, "w") as f:
        for _ in range(n_lines):
            is_anom = random.random() < anomaly_rate
            tag = ("KERNEL_ERR" if is_anom else "-")
            pool = ANOMALY_TEMPLATES if is_anom else NORMAL_TEMPLATES
            msg = random.choice(pool).format(_blk(), random.randint(1, 254), random.randint(1, 254))
            f.write(f"{tag} 1117838570 2005.06.03 R02-M1-N0-C 1 node {msg}\n")
    print(f"wrote {log} ({n_lines} lines, ~{anomaly_rate:.0%} anomalous)")


if __name__ == "__main__":
    make_hdfs()
    make_inline("bgl", "BGL.log")
    make_inline("thunderbird", "Thunderbird.log")
    print("Synthetic data ready in", C.RAW)

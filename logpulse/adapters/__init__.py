from .hdfs_v1 import HdfsV1Adapter

ADAPTERS = {HdfsV1Adapter.name: HdfsV1Adapter}


def get_adapter(cfg, source: str):
    scfg = cfg.source(source)
    return ADAPTERS[scfg["adapter"]](cfg, scfg)

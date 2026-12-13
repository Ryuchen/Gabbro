import os,runpy
from setuptools import setup
os.environ['OMLX_WITH_CUSTOM_KERNEL']='1'
cfg=runpy.run_path('setup.py')['_custom_kernel_build_kwargs']()
cfg['ext_modules']=[m for m in cfg['ext_modules'] if '.attention.' in m.name]
assert len(cfg['ext_modules'])==1
setup(**cfg)

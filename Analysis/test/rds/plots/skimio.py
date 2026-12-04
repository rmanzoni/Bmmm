'''Where the skims live: ROOT files on /pnfs (written through the xrootd
door by the skim jobs), bookkeeping (tasks.json, cutflow_NNN.json, DONE_NNN,
logs) on /work. A skim file is listed only when its task has a DONE marker,
so nothing globs /pnfs (not mounted on the worker nodes).'''

import os
import glob

PNFS_SKIMS = '/pnfs/psi.ch/cms/trivcat/store/user/manzoni/rds_plots_skims'


def pnfs_dir(skims_dir, sample):
    return os.path.join(PNFS_SKIMS, os.path.basename(os.path.normpath(skims_dir)), sample)


def skim_files(skims_dir, sample):
    '''The /pnfs skim files of the DONE tasks of <skims_dir>/<sample>.'''
    done = sorted(glob.glob(os.path.join(skims_dir, sample, 'DONE_*')))
    return [os.path.join(pnfs_dir(skims_dir, sample), 'skim_%s.root' % d.rsplit('_', 1)[1]) for d in done]

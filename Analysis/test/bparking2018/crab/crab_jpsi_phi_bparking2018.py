'''
CRAB3 submitter: Bs -> J/psi(-> mu mu) phi(-> K K) ntuples from the 2018
B-parking data and the UL2018 Bs -> J/psi phi MC, for the b-hadron (pt, |y|)
measurement of the R(Ds) MC correction (studies/bs_kin_20261122/PLAN.md).

Same sandbox / scriptExe mechanism as crab_jpsi_tk_bparking2018.py (see there),
with the inspector selected through crab_script.sh arguments
(INSPECTOR=inspector_jpsi_phi_bparking2018.py MODULE=JpsiPhiBParking2018Inspector).

Differences from the J/psi + track submitter:
  * Data.ignoreLocality = True with a T1/T2 whitelist: the inputs are read over
    AAA, so jobs are not confined to the sites holding the files;
  * output staged at T3_CH_PSI under /store/user/manzoni/<out_dir>/;
  * data AND MC from the same file; MC runs with MC=1 (--mc, gen truth), no
    lumi mask, --savenontrig (the trigger efficiency is then measurable in MC).

Sizing (costing on t3ui07, 22 Nov 2026):
  data  ~110 ev/s, ~48k ev/file -> ~7.5 min/file CPU  -> 10 files/job
  MC    ~19 ev/s (most events have a candidate)        -> 2 files/job

    cmsenv ; source /cvmfs/cms.cern.ch/common/crab-setup.sh
    python3 crab_jpsi_phi_bparking2018.py [--dry] [--only data|mc] [--costing N] [--match BPH2]

Tasks whose project directory already exists in work_area are skipped, so the
full list can be re-run to submit only what is missing (23 Nov 2026: all 22
parking datasets added; BPH1 2018D + MC were submitted on 22 Nov).
'''

import os
import re
import sys
import glob
import argparse
from multiprocessing import Process

from CRABClient.UserUtilities import config
from CRABAPI.RawCommand import crabCommand
from CRABClient.ClientExceptions import ClientException
from http.client import HTTPException

from Bmmm.Analysis.LumiMask import golden_jsons_by_year

# ----------------------------------------------------------------------------
# user knobs
# ----------------------------------------------------------------------------
tag          = '22nov2026'
work_area    = 'crab_jpsi_phi_bparking2018_%s' % tag
out_dir      = 'jpsi_phi_ntuples_bparking2018_%s' % tag     # under /store/user/manzoni/
storage_site = 'T3_CH_PSI'
whitelist    = ['T1_*', 'T2_*']
# AAA read failures / very slow remote reads in the BPH1 2018D task (22-23 Nov 2026)
blacklist    = ['T2_PL_Cyfronet', 'T2_EE_Estonia', 'T2_BR_SPRACE', 'T2_US_MIT']
max_runtime  = 1200     # [min]
# appended to the request names (and output dataset tags) of a resubmission
# round; '' for the original tasks. '_r2' (23 Nov 2026): the 21 tasks of 23 Nov
# 07:31 died on the global redirector -> crab_script.sh redirector fallback
req_suffix   = '_r2'
max_memory   = 3000     # [MB]

# all 2018 B-parking UL MiniAODv2 datasets: parts 1-5 in eras A-D, part 6 only
# in A and B (DBS, 23 Nov 2026: 22 datasets)
PARKING = [(part, era) for era in 'ABCD' for part in range(1, 7) if part <= 5 or era in 'AB']

productions = {
    # name : (dataset, is_mc, files_per_job, total_files or None)
    # 500 of the 2002 files (~24M events): MC statistics well above the data
    # yield per (pt, |y|) bin, at a quarter of the cost
    'mc_BsToJpsiPhi_BMuonFilter': (
        '/BsToJpsiPhi_BMuonFilter_SoftQCDnonD_TuneCP5_13TeV-pythia8-evtgen/'
        'RunIISummer20UL18MiniAODv2-106X_upgrade2018_realistic_v16_L1v1-v2/MINIAODSIM', True, 2, 500),
}
for _part, _era in PARKING:
    productions['data_BPH%d_Run2018%s' % (_part, _era)] = (
        '/ParkingBPH%d/Run2018%s-UL2018_MiniAODv2-v1/MINIAOD' % (_part, _era), False, 10, None)


def create_config(name, dataset, is_mc, files_per_job, total_files, lumimask=None, redirectors=None, infiles=None):
    cmssw_base = os.environ.get('CMSSW_BASE', '')
    if not cmssw_base:
        raise RuntimeError('CMSSW_BASE is not set -- run `cmsenv` first.')
    analysis = os.path.join(cmssw_base, 'src', 'Bmmm', 'Analysis')
    test_dir = os.path.join(analysis, 'test', 'bparking2018')
    helpers  = sorted(glob.glob(os.path.join(test_dir, '*.py')))
    if not any(f.endswith('inspector_jpsi_phi_bparking2018.py') for f in helpers):
        raise RuntimeError('inspector_jpsi_phi_bparking2018.py not found under %s' % test_dir)
    package_dir = os.path.join(analysis, 'python')
    golden_dir  = os.path.join(analysis, 'data', 'golden_jsons')
    golden      = golden_jsons_by_year(golden_dir)
    if '2018' not in golden:
        raise RuntimeError('no 2018 certification JSON in %s' % golden_dir)
    here       = os.path.dirname(os.path.abspath(__file__))
    pylibs_dir = os.path.join(here, 'pylibs')
    if not os.path.isdir(pylibs_dir):
        raise RuntimeError('pylibs/ not found under %s -- run ./make_pylibs.sh there first' % here)

    cfg = config()
    cfg.General.requestName     = ('jpsiphi_%s_%s%s' % (name, tag, req_suffix))[:100]
    cfg.General.workArea        = work_area
    cfg.General.transferOutputs = True
    cfg.General.transferLogs    = True

    cfg.JobType.pluginName = 'Analysis'
    cfg.JobType.psetName   = 'PSet.py'
    cfg.JobType.scriptExe  = 'crab_script.sh'
    cfg.JobType.inputFiles = helpers + [package_dir, pylibs_dir, 'FrameworkJobReport.xml'] \
                             + ([] if is_mc else [golden_dir])
    args = ['INSPECTOR=inspector_jpsi_phi_bparking2018.py',
            'MODULE=JpsiPhiBParking2018Inspector',
            'OUTNAME=jpsi_phi_ntuple']
    args += ['MC=1', 'SAVENONTRIG=1'] if is_mc else ['LUMIMASK=golden_jsons']
    if redirectors:
        args.append('REDIRECTORS=%s' % redirectors)   # crab_script.sh order, comma-separated
    cfg.JobType.scriptArgs  = args
    cfg.JobType.outputFiles = ['jpsi_phi_ntuple.root']
    cfg.JobType.disableAutomaticOutputCollection = True
    cfg.JobType.maxMemoryMB      = max_memory
    cfg.JobType.maxJobRuntimeMin = max_runtime

    if infiles:
        # recovery by file list (the unprocessed files of a killed task): every file is read
        # exactly once, no DBS lumi information needed; golden JSON applied inside the job
        cfg.Data.userInputFiles = [l.strip() for l in open(infiles) if l.strip()]
    else:
        cfg.Data.inputDataset   = dataset
        cfg.Data.inputDBS       = 'global'
    cfg.Data.splitting      = 'FileBased'
    cfg.Data.unitsPerJob    = files_per_job
    if total_files is not None:
        cfg.Data.totalUnits = total_files
    if not is_mc and not infiles:
        # optional custom CRAB lumi mask (golden by default). NB crab report's notFinishedLumis.json
        # is useless for these tasks: the static FrameworkJobReport.xml carries no lumis, so it
        # equals lumisToProcess.json -> recover with --files instead
        cfg.Data.lumiMask   = lumimask or golden['2018']
    cfg.Data.ignoreLocality = True
    cfg.Data.outLFNDirBase  = '/store/user/manzoni/%s' % out_dir
    cfg.Data.publication    = False
    cfg.Data.outputDatasetTag = '%s_%s%s' % (out_dir, name, req_suffix)

    cfg.Site.storageSite = storage_site
    cfg.Site.whitelist   = whitelist
    cfg.Site.blacklist   = blacklist
    return cfg


def submit(cfg):
    try:
        crabCommand('submit', config=cfg)
    except HTTPException as hte:
        print('failed submitting %s: %s' % (cfg.General.requestName, hte.headers))
    except ClientException as cle:
        print('failed submitting %s: %s' % (cfg.General.requestName, cle))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true', help='print the configs, submit nothing')
    ap.add_argument('--only', choices=('data', 'mc'), default=None)
    ap.add_argument('--costing', type=int, default=None, help='cap every task at N input files')
    ap.add_argument('--match', default=None, help='only productions whose name contains this string')
    ap.add_argument('--suffix', default=None, help='override req_suffix (e.g. _r3 for a recovery task)')
    ap.add_argument('--lumimask', default=None, help='custom CRAB lumi mask for data (not notFinishedLumis.json: dummy FJR, see above)')
    ap.add_argument('--files', default=None,
                    help='recovery: text file with the LFNs to process (Data.userInputFiles); use with --match')
    ap.add_argument('--redirectors', default=None,
                    help='comma-separated xrootd redirector order passed to crab_script.sh (REDIRECTORS=)')
    a = ap.parse_args()
    if a.suffix is not None:
        req_suffix = a.suffix

    for name, (dataset, is_mc, fpj, total) in productions.items():
        if a.only and (a.only == 'mc') != is_mc:
            continue
        if a.match and a.match not in name:
            continue
        if a.costing is not None:
            total = a.costing
            name  = name + '_costing'
        cfg = create_config(name, dataset, is_mc, fpj, total, a.lumimask, a.redirectors, a.files)
        print('%-40s %s  files/job %d  total %s  ignoreLocality %s -> %s  lumimask %s  args %s'
              % (cfg.General.requestName, dataset, fpj, total, cfg.Data.ignoreLocality, storage_site,
                 getattr(cfg.Data, 'lumiMask', None), ' '.join(cfg.JobType.scriptArgs)))
        if a.files:
            print('    userInputFiles: %d files from %s' % (len(cfg.Data.userInputFiles), a.files))
        if a.dry:
            continue
        if os.path.isdir(os.path.join(work_area, 'crab_' + cfg.General.requestName)):
            print('    already submitted (project dir exists), skipped')
            continue
        p = Process(target=submit, args=(cfg,))
        p.start()
        p.join()

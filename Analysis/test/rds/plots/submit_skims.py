#!/usr/bin/env python3
'''
Skim the R(Ds) ntuples on the PSI T3 SLURM cluster.

    python3 submit_skims.py --version v1 [--dry-run]            # new manifest + submit
    python3 submit_skims.py --version v1 --resubmit             # only tasks without DONE

A manifest (the list of ntuple files per sample at the time of the call) is
written once per --version to <base>/<version>/manifest.json and reused as is
afterwards, so a version always means the same input files ("apples to
apples"); a new snapshot of the growing productions is a new --version.

Per sample one array job; each task xrdcp's its inputs to /scratch (/pnfs is
not mounted on the worker nodes), runs skim.py, and moves skim_NNN.root +
cutflow_NNN.json: the ROOT file goes to /pnfs (skimio.PNFS_SKIMS/<version>/<sample>/,
through the xrootd door, size checked), the cutflow to <base>/<version>/<sample>/,
then DONE_NNN there. Nothing big is written to /work.
The code (skim.py, rds_selection.py) is snapshot into <base>/<version>/code so
editing the working copy cannot change running jobs.
'''

import os
import sys
import json
import glob
import shutil
import argparse
import datetime
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skimio                                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PNFS = '/pnfs/psi.ch/cms/trivcat/store/user/manzoni'
XROOTD = 'root://t3dcachedb03.psi.ch:1094/'
CMSSW = '/work/manzoni/rds/CMSSW_16_0_8'

SAMPLES = {
    # name: (pnfs dir, is_mc, files per task)
    'data':   ('rds_data_bparking2018_free_04nov26', False, 6),
    'signal': ('rds_mc_ul18_free_04nov26/BsToDsL_DsToPhiKKPi_TauToMuNuNu_TuneCP5_13TeV_pythia8-evtgen', True, 6),
    'hb':     ('rds_mc_ul18_free_04nov26/HbToDsMu_DsToPhiKKPi_TuneCP5_13TeV_pythia8-evtgen', True, 6),
}
# QCD MuEnrichedPt5 UL18 (02dec26 production, 3 Dec 2026): MC without the truth requirement (--no-truth)
QCD_BINS = ['15to20', '20to30', '30to50', '50to80', '80to120', '120to170', '170to300', '300to470']
for _b in QCD_BINS:
    SAMPLES['qcd_' + _b] = ('rds_qcd_pt%s_mupt5_ul18_free_02dec26' % _b, 'qcd', 6)
# QCD 04dec26 (CRAB, a8985ae gen matching, 5 Dec 2026): --qcd-prod 04dec26 (skims qcd_v2). One merged
# rds_ntuple_<job>.root per CRAB job (3 MiniAOD files, vs 2 per SLURM chunk) -> 4 files per task.
QCD_04DEC26 = {'qcd_' + _b: ('rds_qcd_mupt5_ul18_free_04dec26/QCD_Pt-%sTo%s_MuEnrichedPt5_TuneCP5_13TeV-pythia8' % tuple(_b.split('to')),
                             'qcd', 4) for _b in QCD_BINS}

JOB = '''#!/bin/bash
#SBATCH --job-name=rdsskim_{version}_{sample}
#SBATCH --partition=standard
#SBATCH --account=t3
#SBATCH --time=180
#SBATCH --mem=4000
#SBATCH --array={array}
#SBATCH --output={out}/log/task_%a.log
set -o pipefail
TASK=$(printf %03d $SLURM_ARRAY_TASK_ID)
export X509_USER_PROXY={proxy}
export PYTHONNOUSERSITE=1
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd {cmssw}/src && eval `scramv1 runtime -sh` && cd - >/dev/null
SCR=/scratch/$USER/rdsskim_{version}_{sample}_${{SLURM_ARRAY_JOB_ID}}_$TASK
mkdir -p $SCR && cd $SCR || exit 1
trap 'rm -rf $SCR' EXIT
echo "host $(hostname) start $(date)"
INPUTS=$(python3 -c "import json; print(' '.join(json.load(open('{out}/tasks.json'))[int('$SLURM_ARRAY_TASK_ID')]))")
LOCAL=""
for f in $INPUTS; do
    b=$(basename $f)
    xrdcp -s --retry 3 {xrootd}$f $b || {{ echo "xrdcp failed: $f"; exit 2; }}
    LOCAL="$LOCAL $b"
done
python3 -u {code}/skim.py {mcflag} --out skim_$TASK.root --cutflow cutflow_$TASK.json $LOCAL || exit 3
xrdcp -f -s skim_$TASK.root {xrootd}{pnfs_out}/skim_$TASK.root || {{ echo "xrdcp of the output failed"; exit 4; }}
REMOTE=$(xrdfs {xrootd_host} stat {pnfs_out}/skim_$TASK.root | awk '/Size:/{{print $2}}')
[ "$REMOTE" = "$(stat -c%s skim_$TASK.root)" ] || {{ echo "size mismatch on /pnfs ($REMOTE)"; exit 5; }}
mv cutflow_$TASK.json {out}/ && touch {out}/DONE_$TASK
echo "done $(date)"
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', required=True)
    ap.add_argument('--base', default='/work/manzoni/rds/plots_rds/skims')
    ap.add_argument('--samples', nargs='+', default=list(SAMPLES))
    ap.add_argument('--resubmit', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--qcd-prod', choices=('02dec26', '04dec26'), default='02dec26',
                    help='QCD production for the qcd_* samples (02dec26: SLURM rds_chunk*, 04dec26: CRAB rds_ntuple_*)')
    a = ap.parse_args()
    if a.qcd_prod == '04dec26':
        SAMPLES.update(QCD_04DEC26)

    vdir = os.path.join(a.base, a.version)
    man_path = os.path.join(vdir, 'manifest.json')
    # one snapshot per sample, taken the first time that sample is requested
    # for this version and never changed afterwards
    man = json.load(open(man_path)) if os.path.exists(man_path) else {'samples': {}}
    changed = False
    for s in a.samples:
        if s in man['samples']:
            print('%-7s manifest from %s: %d files' % (s, man['samples'][s]['created'],
                                                      len(man['samples'][s]['files'])))
            continue
        if a.resubmit:
            sys.exit('no manifest for %s in %s' % (s, a.version))
        files = sorted(set(glob.glob(os.path.join(PNFS, SAMPLES[s][0], '**', 'rds_chunk*.root' if (SAMPLES[s][1] == 'qcd' and a.qcd_prod == '02dec26') else 'rds_ntuple_*.root'),
                                     recursive=True)))
        man['samples'][s] = {'created': datetime.datetime.now().isoformat(timespec='seconds'),
                             'files': files, 'bytes': sum(os.path.getsize(f) for f in files)}
        changed = True
        print('%-7s new snapshot: %5d files %7.1f GB' % (s, len(files), man['samples'][s]['bytes'] / 1e9))
    if changed and not a.dry_run:
        os.makedirs(vdir, exist_ok=True)
        json.dump(man, open(man_path, 'w'), indent=1)

    code = os.path.join(vdir, 'code')
    if not a.dry_run and not os.path.isdir(code):
        os.makedirs(code)
        for f in ('skim.py', 'rds_selection.py', 'submit_skims.py', 'skimio.py'):
            shutil.copy(os.path.join(HERE, f), code)

    proxy = os.path.expanduser('~/.x509up_rdsskim')
    src = subprocess.check_output(['voms-proxy-info', '--path'], text=True).strip()
    if not a.dry_run:
        shutil.copy(src, proxy)
        os.chmod(proxy, 0o600)

    for s in a.samples:
        files = man['samples'][s]['files']
        if not files:
            print('%s: no files, skipped' % s)
            continue
        out = os.path.join(vdir, s)
        nper = SAMPLES[s][2]
        tasks = [files[i:i + nper]
                 for i in range(0, len(files), nper)]
        todo = list(range(len(tasks)))
        if a.resubmit:
            todo = [i for i in todo if not os.path.exists(os.path.join(out, 'DONE_%03d' % i))]
            if not todo:
                print('%s: all %d tasks done' % (s, len(tasks)))
                continue
        array = ','.join(map(str, todo)) if a.resubmit else '0-%d' % (len(tasks) - 1)
        pnfs_out = skimio.pnfs_dir(vdir, s)
        script = JOB.format(version=a.version, sample=s, array=array, out=out, proxy=proxy,
                            cmssw=CMSSW, xrootd=XROOTD, code=code, pnfs_out=pnfs_out,
                            xrootd_host=XROOTD.rstrip('/'),
                            mcflag=('--mc --no-truth' if SAMPLES[s][1] == 'qcd' else '--mc' if SAMPLES[s][1] else ''))
        print('%-7s %d tasks (%d to run)' % (s, len(tasks), len(todo)))
        if a.dry_run:
            continue
        os.makedirs(os.path.join(out, 'log'), exist_ok=True)
        os.makedirs(pnfs_out, exist_ok=True)
        json.dump(tasks, open(os.path.join(out, 'tasks.json'), 'w'))
        path = os.path.join(out, 'job.sh')
        open(path, 'w').write(script)
        print(subprocess.check_output(['sbatch', path], text=True).strip())


if __name__ == '__main__':
    main()

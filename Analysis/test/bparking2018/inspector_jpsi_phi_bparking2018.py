'''
Bs -> J/psi(-> mu mu) phi(-> K K) ntuplizer entry point for the 2018 B-parking
data (ParkingBPH1-6, UL2018 MiniAODv2) and the UL2018 MC. The logic lives in the
package (Bmmm.Analysis.JpsiPhiBParking2018Inspector); selection in
Bmmm.Analysis.JpsiPhiCuts, schema in Bmmm.Analysis.JpsiPhiBranches.

Data needs a certification mask (the inspector refuses to start without one):

python3 inspector_jpsi_phi_bparking2018.py --inputFiles=<file.root or LFN> \
    --filename=jpsi_phi_bph2018 --lumi-mask=golden --maxevents=2000 --logfreq=100

MC:

python3 inspector_jpsi_phi_bparking2018.py --inputFiles=<file.root or LFN> \
    --filename=jpsi_phi_mc --mc --savenontrig --maxevents=2000 --logfreq=100
'''

from Bmmm.Analysis.JpsiPhiBParking2018Inspector import JpsiPhiBParking2018Inspector


if __name__ == '__main__':
    JpsiPhiBParking2018Inspector().main()

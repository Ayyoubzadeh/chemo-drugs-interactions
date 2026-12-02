#!/bin/bash
# Auto-generated docking script — CYP3A4 (1TQN)

obabel docking\Pazufloxacin.sdf -O docking\Pazufloxacin.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Pazufloxacin.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Pazufloxacin_docked.pdbqt --log docking\Pazufloxacin_docking.log

obabel docking\Cabergoline.sdf -O docking\Cabergoline.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Cabergoline.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Cabergoline_docked.pdbqt --log docking\Cabergoline_docking.log

obabel docking\Prulifloxacin.sdf -O docking\Prulifloxacin.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Prulifloxacin.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Prulifloxacin_docked.pdbqt --log docking\Prulifloxacin_docking.log

obabel docking\Enasidenib.sdf -O docking\Enasidenib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Enasidenib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Enasidenib_docked.pdbqt --log docking\Enasidenib_docking.log

obabel docking\Temsirolimus.sdf -O docking\Temsirolimus.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Temsirolimus.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Temsirolimus_docked.pdbqt --log docking\Temsirolimus_docking.log

obabel docking\Methotrexate.sdf -O docking\Methotrexate.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Methotrexate.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Methotrexate_docked.pdbqt --log docking\Methotrexate_docking.log

obabel docking\Dienogest.sdf -O docking\Dienogest.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Dienogest.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Dienogest_docked.pdbqt --log docking\Dienogest_docking.log

obabel docking\Levofloxacin.sdf -O docking\Levofloxacin.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Levofloxacin.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Levofloxacin_docked.pdbqt --log docking\Levofloxacin_docking.log

obabel docking\Tucatinib.sdf -O docking\Tucatinib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Tucatinib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Tucatinib_docked.pdbqt --log docking\Tucatinib_docking.log

obabel docking\Nilotinib.sdf -O docking\Nilotinib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Nilotinib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Nilotinib_docked.pdbqt --log docking\Nilotinib_docking.log

obabel docking\Norfloxacin.sdf -O docking\Norfloxacin.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Norfloxacin.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Norfloxacin_docked.pdbqt --log docking\Norfloxacin_docking.log

obabel docking\Sorafenib.sdf -O docking\Sorafenib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Sorafenib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Sorafenib_docked.pdbqt --log docking\Sorafenib_docking.log

obabel docking\Vincristine.sdf -O docking\Vincristine.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Vincristine.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Vincristine_docked.pdbqt --log docking\Vincristine_docking.log

obabel docking\Leuprolide.sdf -O docking\Leuprolide.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Leuprolide.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Leuprolide_docked.pdbqt --log docking\Leuprolide_docking.log

obabel docking\Enzalutamide.sdf -O docking\Enzalutamide.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Enzalutamide.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Enzalutamide_docked.pdbqt --log docking\Enzalutamide_docking.log

obabel docking\Selumetinib.sdf -O docking\Selumetinib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Selumetinib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Selumetinib_docked.pdbqt --log docking\Selumetinib_docking.log

obabel docking\Everolimus.sdf -O docking\Everolimus.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Everolimus.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Everolimus_docked.pdbqt --log docking\Everolimus_docking.log

obabel docking\Niguldipine.sdf -O docking\Niguldipine.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Niguldipine.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Niguldipine_docked.pdbqt --log docking\Niguldipine_docking.log

obabel docking\Dexniguldipine.sdf -O docking\Dexniguldipine.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Dexniguldipine.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Dexniguldipine_docked.pdbqt --log docking\Dexniguldipine_docking.log

obabel docking\Vinblastine.sdf -O docking\Vinblastine.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Vinblastine.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Vinblastine_docked.pdbqt --log docking\Vinblastine_docking.log

obabel docking\Ciprofloxacin.sdf -O docking\Ciprofloxacin.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Ciprofloxacin.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Ciprofloxacin_docked.pdbqt --log docking\Ciprofloxacin_docking.log

obabel docking\Gatifloxacin.sdf -O docking\Gatifloxacin.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Gatifloxacin.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Gatifloxacin_docked.pdbqt --log docking\Gatifloxacin_docking.log

obabel docking\Mycophenolate_mofetil.sdf -O docking\Mycophenolate_mofetil.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Mycophenolate_mofetil.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Mycophenolate_mofetil_docked.pdbqt --log docking\Mycophenolate_mofetil_docking.log

obabel docking\Imatinib.sdf -O docking\Imatinib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Imatinib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Imatinib_docked.pdbqt --log docking\Imatinib_docking.log

obabel docking\Ceritinib.sdf -O docking\Ceritinib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Ceritinib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Ceritinib_docked.pdbqt --log docking\Ceritinib_docking.log

obabel docking\Apalutamide.sdf -O docking\Apalutamide.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Apalutamide.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Apalutamide_docked.pdbqt --log docking\Apalutamide_docking.log

obabel docking\Sirolimus.sdf -O docking\Sirolimus.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Sirolimus.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Sirolimus_docked.pdbqt --log docking\Sirolimus_docking.log

obabel docking\Celecoxib.sdf -O docking\Celecoxib.pdbqt --gen3d -h
vina --receptor receptor_CYP3A4.pdbqt --ligand docking\Celecoxib.pdbqt --center_x 8.0 --center_y 12.0 --center_z 2.0 --size_x 22.0 --size_y 22.0 --size_z 22.0 --exhaustiveness 8 --out docking\Celecoxib_docked.pdbqt --log docking\Celecoxib_docking.log

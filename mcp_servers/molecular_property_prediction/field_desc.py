ADMET_FIELD_DESCRIPTIONS = {
    # Physical Properties
    "MW": {
        "name": "Molecular Weight",
        "description": "The molecular weight of the compound in Daltons (Da)",
        "recommended_range": [100, 500],
        "unit": "Da"
    },
    "nha": {
        "name": "Number of Hydrogen Acceptors",
        "description": "Count of hydrogen bond acceptor atoms (N, O, S)",
        "recommended_range": [0, 10],
        "unit": "count"
    },
    "nhd": {
        "name": "Number of Hydrogen Donors",
        "description": "Count of hydrogen bond donor atoms (N-H, O-H)",
        "recommended_range": [0, 5],
        "unit": "count"
    },
    "nrot": {
        "name": "Number of Rotatable Bonds",
        "description": "Count of non-ring single bonds that can rotate",
        "recommended_range": [0, 10],
        "unit": "count"
    },
    "nring": {
        "name": "Number of Rings",
        "description": "Count of rings in the molecule",
        "recommended_range": [0, 6],
        "unit": "count"
    },
    "max_ring": {
        "name": "Maximum Ring Size",
        "description": "Size of the largest ring in the molecule",
        "recommended_range": [0, 18],
        "unit": "atoms"
    },
    "n_het": {
        "name": "Number of Heteroatoms",
        "description": "Count of non-carbon atoms (N, O, S, P, etc.)",
        "recommended_range": [1, 15],
        "unit": "count"
    },
    "total_charge": {
        "name": "Total Charge",
        "description": "Net charge of the molecule",
        "recommended_range": [-4, 4],
        "unit": "charge"
    },
    "nRigid": {
        "name": "Number of Rigid Bonds",
        "description": "Count of bonds that cannot rotate",
        "recommended_range": [0, 20],
        "unit": "count"
    },
    "Flexibility": {
        "name": "Molecular Flexibility",
        "description": "Ratio of rotatable bonds to rigid bonds (nRot/nRigid)",
        "recommended_range": [0, 0.3],
        "unit": "ratio"
    },
    "nStereoCenters": {
        "name": "Number of Stereo Centers",
        "description": "Count of chiral centers in the molecule",
        "recommended_range": [0, 2],
        "unit": "count"
    },
    "tpsa": {
        "name": "Topological Polar Surface Area",
        "description": "Sum of surface areas of polar atoms",
        "recommended_range": [0, 140],
        "unit": "Å²"
    },
    
    # Solubility and Lipophilicity
    "solubility_aqsoldb": {
        "name": "Aqueous Solubility",
        "description": "Log of the aqueous solubility",
        "recommended_range": [-4, 0.5],
        "unit": "log mol/L"
    },
    "logP": {
        "name": "Octanol-Water Partition Coefficient",
        "description": "Log of the octanol/water partition coefficient",
        "recommended_range": [0, 3],
        "unit": "log P"
    },
    "lipophilicity_astrazeneca": {
        "name": "Distribution Coefficient at pH 7.4",
        "description": "LogD at physiological pH 7.4",
        "recommended_range": [1, 3],
        "unit": "log D"
    },
    
    # Absorption and Permeability
    "caco2_wang": {
        "name": "Caco-2 Permeability",
        "description": "Apparent permeability coefficient in Caco-2 cells",
        "recommended_range": [-5.15, 0.5],
        "unit": "log10(cm/s)"
    },
    "HIA": {
        "name": "Human Intestinal Absorption",
        "description": "Predicted human intestinal absorption",
        "recommended_range": None,
        "unit": "probability"
    },
    "bioavailability_ma": {
        "name": "Oral Bioavailability",
        "description": "Predicted oral bioavailability (positive if ≥ 20%)",
        "recommended_range": None,
        "unit": "probability"
    },
    
    # Distribution
    "ppbr_az": {
        "name": "Plasma Protein Binding",
        "description": "Human plasma protein binding rate",
        "recommended_range": None,
        "unit": "%"
    },
    "bbb_martins": {
        "name": "Blood-Brain Barrier Penetration",
        "description": "Predicted blood-brain barrier penetration",
        "recommended_range": None,
        "unit": "probability"
    },
    "vdss_lombardo": {
        "name": "Volume of Distribution",
        "description": "Volume of distribution at steady state in humans",
        "recommended_range": None,
        "unit": "L/kg"
    },
    
    # Metabolism
    "CYP2C9_inhibition": {
        "name": "CYP2C9 Inhibition",
        "description": "Probability of inhibiting CYP2C9 enzyme",
        "recommended_range": None,
        "unit": "probability"
    },
    "CYP2D6_inhibition": {
        "name": "CYP2D6 Inhibition",
        "description": "Probability of inhibiting CYP2D6 enzyme",
        "recommended_range": None,
        "unit": "probability"
    },
    "CYP3A4_inhibition": {
        "name": "CYP3A4 Inhibition",
        "description": "Probability of inhibiting CYP3A4 enzyme",
        "recommended_range": None,
        "unit": "probability"
    },
    
    # Excretion
    "clearance_hepatocyte_az": {
        "name": "Hepatocyte Clearance",
        "description": "Clearance in human hepatocytes",
        "recommended_range": None,
        "unit": "ml/(min*kg)"
    },
    "clearance_microsome_az": {
        "name": "Microsomal Clearance",
        "description": "Clearance in human microsomes",
        "recommended_range": None,
        "unit": "ml/(min*kg)"
    },
    "half_life_obach": {
        "name": "Half-Life",
        "description": "Predicted half-life in humans",
        "recommended_range": None,
        "unit": "hours"
    },
    
    # Toxicity
    "ames": {
        "name": "AMES Mutagenicity",
        "description": "Predicted mutagenicity in Ames test",
        "recommended_range": None,
        "unit": "probability"
    },
    "dili": {
        "name": "Drug-Induced Liver Injury",
        "description": "Probability of causing drug-induced liver injury",
        "recommended_range": None,
        "unit": "probability"
    },
    "herg": {
        "name": "hERG Block",
        "description": "Probability of blocking hERG channel",
        "recommended_range": None,
        "unit": "probability"
    },
    "hERG_binding": {
        "name": "hERG IC50",
        "description": "Half maximal inhibitory concentration for hERG",
        "recommended_range": None,
        "unit": "μM"
    },
    
    # Drug-likeness Rules
    "lipinski_rule": {
        "name": "Lipinski's Rule of Five",
        "description": "Compliance with Lipinski's rule of five",
        "recommended_range": None,
        "unit": "compliance"
    },
    "veber_rule": {
        "name": "Veber's Rule",
        "description": "Compliance with Veber's rule",
        "recommended_range": None,
        "unit": "compliance"
    },
    "ghose_rule": {
        "name": "Ghose's Rule",
        "description": "Compliance with Ghose's rule",
        "recommended_range": None,
        "unit": "compliance"
    },
    "egan_rule": {
        "name": "Egan's Rule",
        "description": "Compliance with Egan's rule",
        "recommended_range": None,
        "unit": "compliance"
    }
}
import streamlit as st
import torch
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from torch_geometric.utils import from_smiles
from torch_geometric.nn import AttentiveFP

from model_configs import MODEL_CONFIGS

# ============================================
# DEVICE
# ============================================

device = torch.device("cpu")

# ============================================
# MODEL LOADER
# ============================================

def load_model(name):
    cfg = MODEL_CONFIGS[name]

    model = AttentiveFP(
        in_channels=9,
        hidden_channels=cfg["hidden_channels"],
        out_channels=1,
        edge_dim=3,
        num_layers=cfg["num_layers"],
        num_timesteps=2,
        dropout=cfg["dropout"]
    ).to(device)

    model.load_state_dict(torch.load(f"model_{name}_tuned.pt", map_location=device))
    model.eval()

    return model

# ============================================
# LOAD MODELS (cached)
# ============================================

@st.cache_resource
def load_all_models():
    models = {}
    for name in MODEL_CONFIGS.keys():
        models[name] = load_model(name)
    return models

models = load_all_models()

# ============================================
# GRAPH
# ============================================

def smiles_to_graph(smiles):
    g = from_smiles(smiles)
    g.x = g.x.float()
    return g

# ============================================
# PREDICTION
# ============================================

def predict(smiles):
    g = smiles_to_graph(smiles)

    node_feats = g.x.to(device)
    edge_index = g.edge_index.to(device)
    edge_attr = g.edge_attr.to(device)
    batch = torch.zeros(node_feats.size(0), dtype=torch.long).to(device)

    preds = {}

    with torch.no_grad():
        for name, model in models.items():
            out = model(node_feats, edge_index, edge_attr, batch)
            preds[name] = out.item()

    return preds

# ============================================
# MOLECULE IMAGE
# ============================================

def get_molecule_image(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=(300, 300))

# ============================================
# UI
# ============================================

st.title("Molecular Property Predictor")

smiles_input = st.text_input("Enter SMILES")

if st.button("Predict"):

    if not smiles_input:
        st.warning("Please enter a SMILES string")
    else:
        try:
            preds = predict(smiles_input)

            col1, col2 = st.columns(2)

            # LEFT → TABLE
            with col1:
                st.subheader("Predicted Properties")

                df = pd.DataFrame({
                    "Property": list(preds.keys()),
                    "Value (eV)": [round(v, 4) for v in preds.values()]
                })

                st.dataframe(df)

            # RIGHT → IMAGE
            with col2:
                st.subheader("Molecule Structure")

                img = get_molecule_image(smiles_input)

                if img:
                    st.image(img)
                else:
                    st.error("Invalid SMILES")

        except Exception as e:
            st.error(f"Error: {str(e)}")

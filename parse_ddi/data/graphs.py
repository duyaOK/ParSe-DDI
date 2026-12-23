from __future__ import annotations

import torch
from rdkit import Chem
from torch_geometric.data import Data


def smiles_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    nodes = torch.tensor([
        [atom.GetAtomicNum(), atom.GetTotalDegree(), atom.GetFormalCharge(),
         int(atom.GetHybridization()), int(atom.GetIsAromatic())]
        for atom in molecule.GetAtoms()
    ], dtype=torch.float32)
    edges = []
    edge_attributes = []
    for bond in molecule.GetBonds():
        source, target = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        attributes = [
            bond_type == Chem.BondType.SINGLE,
            bond_type == Chem.BondType.DOUBLE,
            bond_type == Chem.BondType.TRIPLE,
            bond_type == Chem.BondType.AROMATIC,
        ]
        edges.extend(((source, target), (target, source)))
        edge_attributes.extend((attributes, attributes))
    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges else torch.empty((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(edge_attributes, dtype=torch.float32)
        if edge_attributes else torch.empty((0, 4), dtype=torch.float32)
    )
    return Data(x=nodes, edge_index=edge_index, edge_attr=edge_attr)

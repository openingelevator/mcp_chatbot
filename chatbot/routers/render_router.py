
import asyncio
from concurrent.futures import ProcessPoolExecutor
from fastapi import APIRouter, Body

from pydantic import BaseModel
from rdkit import Chem
from rdkit.Chem import AllChem

from utils.api_response import ApiResponse

router = APIRouter(prefix="/render", tags=["render"])
process_pool = ProcessPoolExecutor(max_workers=8)
async def to_thread(func, *args, **kwargs):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(process_pool, func, *args, **kwargs)

def generate_mol_block(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles) # type: ignore
    mol = Chem.AddHs(mol) # type: ignore
    AllChem.EmbedMolecule(mol, AllChem.ETKDG()) # type: ignore
    AllChem.MMFFOptimizeMolecule(mol) # type: ignore
    return Chem.MolToMolBlock(mol) # type: ignore

class SmilesData(BaseModel):
    smiles: str
@router.post('/getMolBlock_with_3D')
async def generate_3D_molblock(request: SmilesData):
    try:
        mol_block = await to_thread(generate_mol_block, request.smiles)
        return ApiResponse.success(data=mol_block)
    except Exception as e:
        return ApiResponse.error(code=-1, msg=f'error: fail to parse smile->mol. {request.smiles}, {e}')
from chatbot.flow_stable.utils import http_request
from typing import List, AsyncGenerator, Any
from chatbot.flow_stable.api_model import APIModel  
from pydantic import BaseModel
import asyncio

class OptimizedMolecule(BaseModel):
    optimized: str
    reason: str

async def retrieve_molecules_from_pocket(pocket_name: str, k: int = 10):
    """
    给定蛋白口袋名称（ PDB ID），返回可能结合的候选小分子药物及其评分。

    :param pocket_name: PDB ID
    :param k: 返回的候选小分子数量，默认为 10
    :return: 
        - 若成功，返回字典：
            {
                "status": "success",
                "results": [
                    {"name": str, "score": float},  # 小分子名称与匹配得分
                    ...
                ]
            }
        - 若失败，返回字典：
            {
                "status": "error",
                "message": str  # 错误信息
            }
    """
    url = "http://101.126.67.113:8020"
    try:
        url = f"{url}/retrieve_mol_from_pocket"
        response = await http_request(
            "post", url, json={"pocket_name": pocket_name, "k": k}
        )
        if response:
            return response.json()['results']
        return {"status": "error", "message": "请求失败"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
    

async def call_multi_denovo_api(index_list: List[str], n_samples: int = 1):
    """
    调用 multi_denovo API 生成分子 SMILES 表达式。

    :param index_list: 索引列表，例如 ["1a0q", "1a1q"]
    :param n_samples: 每个索引生成的样本数量，默认为 1

    :return: 返回一个字典，格式如下：
        {
            "status": "success",
            "parameters": {
                "index_list": [...],
                "n_samples": ...
            },
            "generated_smiles": {
                "索引1": [SMILES1, SMILES2, ...],
                "索引2": [...],
                ...
            }
        }

        若请求失败，则返回：
        {
            "error": "错误描述"
        }
    """
    MULTI_DENOVO_URL="http://101.126.67.113:8444/multi_denovo"
    try:
        request_data = {"index_list": index_list, "n_samples": n_samples}
        response = await http_request(
            "post",
            MULTI_DENOVO_URL,
            json=request_data,
            headers={"Content-Type": "application/json"},
            timeout=1000,
        )

        if response:
            return response.json()['generated_smiles']
        else:
            return {"error": "multi_denovo API请求失败"}

    except Exception as e:
        return {"error": f"调用multi_denovo API时发生错误: {str(e)}"} 

async def optimize_molecules_for_pdbs(pdbs_with_requirements, disease_name=None) -> AsyncGenerator[Any, None]:
    """
    输入：disease2pdb.py返回的结果（每个元素包含pdb_id, ligand_requirements等）
    对每个pdb_id：
      - 用retrieve_molecules_from_pocket和call_multi_denovo_api各取5个分子
      - 对每个分子结合ligand_requirements用大模型优化
    返回：每个pdb_id下，原始分子、优化建议/新分子
    """
    api_model = APIModel()
    results = []

    async def process_single_pdb(pdb_info):
        pdb_id = pdb_info['pdb_id']
        ligand_req = pdb_info['ligand_requirements']
        
        # 并发获取pocket分子和denovo分子
        pocket_task = retrieve_molecules_from_pocket(pdb_id, k=5)
        denovo_task = call_multi_denovo_api([pdb_id], n_samples=5)
        
        pocket_mols, denovo_result = await asyncio.gather(pocket_task, denovo_task)
        
        # 处理pocket分子
        if isinstance(pocket_mols, dict) and pocket_mols.get("status") == "error":
            pocket_mol_names = []
        else:
            pocket_mol_names = [item["name"] for item in pocket_mols][:5]
        
        # 处理denovo分子
        if isinstance(denovo_result, dict) and denovo_result.get("error"):
            denovo_mol_names = []
        else:
            denovo_mol_names = denovo_result.get(pdb_id, [])[:5]
            
        all_mols = pocket_mol_names + denovo_mol_names
        
        # 并发优化所有分子
        async def optimize_single_molecule(mol):
            messages = [
                {"role": "system", "content": "你是药物分子优化专家。请根据疾病、PDB结构和理想配体需求，优化给定分子。"},
                {"role": "user", "content": f"""
                已知疾病：{disease_name or ''}
                PDB编号：{pdb_id}
                分子：{mol}
                理想配体分子要求：{ligand_req}
                请根据上述要求，优化该分子的结构（如有必要可给出新的SMILES）,并用一段中文描述优化理由。
                """}
            ]
            try:
                result = await api_model.parse_structured_output(
                    messages=messages,
                    response_model=OptimizedMolecule,
                    temperature=0.7
                )
                optimized = result.optimized
                reason = result.reason
            except Exception as e:
                optimized = mol
                reason = f"优化失败: {str(e)}"
                
            return {
                'original': mol,
                'optimized': optimized,
                'reason': reason
            }
        
        # 并发执行所有分子的优化
        optimized_mols = await asyncio.gather(
            *[optimize_single_molecule(mol) for mol in all_mols]
        )
        
        return {
            'pdb_id': pdb_id,
            'molecules': optimized_mols,
            '_pdb_info_ref': pdb_info
        }
    
    # 并发处理所有PDB
    results = []
    tasks = [process_single_pdb(pdb_info) for pdb_info in pdbs_with_requirements]
    
    for future in asyncio.as_completed(tasks):
        result = await future
        results.append(result)
        yield {
            'status': 'partial',
            'result': result
        }
    
    yield {
        'status': 'final',
        'results': results
    }
    
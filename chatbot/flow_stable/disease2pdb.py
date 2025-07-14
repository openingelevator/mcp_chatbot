from chatbot.flow_stable.utils import http_request
API_BASE_URL = "http://101.126.67.113:8020"
from chatbot.flow_stable.api_model import APIModel
from Bio import Entrez
import asyncio
Entrez.email = "hujie@dp.tech"
import requests
from pydantic import BaseModel
from typing import AsyncGenerator, Any
import json_repair

class TargetAnalysisResult(BaseModel):
    score: int
    reason: str

class PDBInfo(BaseModel):
    pdb_id: str
    description: str
    score: int
    reason: str

class LigandRequirements(BaseModel):
    requirements: str

class PDBWithLigandRequirements(BaseModel):
    pdb_id: str
    description: str
    score: int
    reason: str
    ligand_requirements: str

async def retrieve_targets_from_disease(disease: str):
    """
    输入疾病名称，返回潜在相关的靶点信息。

    :param disease: 疾病名称（英文）
    :return: 字典，包含以下字段：
        - status (str): 请求状态，"success" 表示成功，"error" 表示失败
        - disease (str): 用户输入的疾病名称
        - best_match (str): 与输入最相似的匹配疾病名称（中文）
        - match_score (int): 匹配相似度得分（0-100）
        - targets (List[str]): 与疾病相关的靶点列表，如无靶点则返回 ["无靶点"]
    """
    try:
        url = f"{API_BASE_URL}/retrieve_target_from_disease"
        response = await http_request(
            "post", url, json={"disease": disease}
        )
        if response:
            return response.json()["targets"]
        return {"status": "error", "message": "请求失败"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
    
def query_pubmed_ids(pdb_ids):
    url = "https://data.rcsb.org/graphql"
    query = """
    query {
      entries(entry_ids: %s) {
        rcsb_id
        rcsb_primary_citation {
          pdbx_database_id_PubMed
        }
      }
    }
    """ % str(pdb_ids).replace("'", '"')  # 转换成 GraphQL 接受的格式

    response = requests.post(url, json={"query": query})
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"查询失败，状态码: {response.status_code}")

async def fetch_abstract(pubmed_id: str):
    # 用 Entrez 异步方式拉取摘要（用线程池包装同步API）
    loop = asyncio.get_event_loop()
    def fetch():
        try:
            with Entrez.efetch(db="pubmed", id=pubmed_id, rettype="abstract", retmode="xml") as handle:
                records = Entrez.read(handle)
                article = records['PubmedArticle'][0]
                abstract_list = article['MedlineCitation']['Article']['Abstract']['AbstractText']
                return "\n".join(str(text) for text in abstract_list).strip()
        except Exception as e:
            return f"获取摘要出错：{e}"

    return await loop.run_in_executor(None, fetch)

async def get_abstracts_for_pdbs(pdb_ids):
    data = query_pubmed_ids(pdb_ids)
    if not data:
        return [(pdb_id, " GraphQL 查询失败") for pdb_id in pdb_ids]

    entries = data.get("data", {}).get("entries", [])

    # 构建 PDB → PubMed 映射
    pdb_to_pubmed = {
        entry["rcsb_id"]: entry.get("rcsb_primary_citation", {}).get("pdbx_database_id_PubMed")
        for entry in entries
    }

    async def get_abstract_for_pdb(pdb_id):
        pubmed_id = pdb_to_pubmed.get(pdb_id)
        if pubmed_id:
            abstract = await fetch_abstract(pubmed_id)
            return (pdb_id, abstract)
        else:
            return (pdb_id, "未找到 PubMed ID")

    # 并行获取所有PDB的摘要
    return await asyncio.gather(*[get_abstract_for_pdb(pdb_id) for pdb_id in pdb_ids])


async def analyze_pdbs_with_llm(pdb_ids, disease) -> AsyncGenerator[Any, None]:
    """
    对每个PDB编号，获取简介并用大模型分析打分，返回前三个最有可能有效的PDB。
    同时支持并行处理和实时返回单个PDB的分析结果。
    """
    api_model = APIModel()
    # 批量获取摘要
    abstracts = await get_abstracts_for_pdbs(pdb_ids)
    pdb_infos = []
    
    async def analyze_single_pdb(pdb_id, desc):
        messages = [
            {"role": "system", "content": "请分析PDB结构与疾病的相关性，并给出有效性评分。"},
            {"role": "user", "content": f"已知疾病：{disease}\nPDB编号：{pdb_id}\n结构简介：{desc}\n请分析该PDB结构与该疾病的相关性，并给出0-100的有效性评分，使用中文简要说明理由。"}
        ]
        try:
            result = await api_model.parse_structured_output(
                messages=messages,
                response_model=TargetAnalysisResult,
                temperature=0.7
            )
            score = result.score
            reason = result.reason
        except Exception as e:
            score = 0
            reason = f"解析失败: {str(e)}"
        
        return {
            'pdb_id': pdb_id,
            'description': desc,
            'score': score,
            'reason': reason
        }
    
    # 创建所有PDB分析任务
    tasks = [analyze_single_pdb(pdb_id, desc) for pdb_id, desc in abstracts]
    
    # 使用as_completed并行执行任务，并在每个任务完成时立即返回结果
    for future in asyncio.as_completed(tasks):
        result = await future
        pdb_infos.append(result)
        # 实时返回单个PDB的分析结果
        yield {
            'status': 'partial',
            'result': result
        }
    
    # 按分数排序，取前三
    pdb_infos.sort(key=lambda x: x['score'], reverse=True)
    top_results = pdb_infos[:3]
    
    # 最后返回汇总结果
    yield {
        'status': 'final',
        'top_results': top_results,
        'all_results': pdb_infos
    }


async def analyze_ligand_requirements_with_llm(disease, top_pdbs) -> AsyncGenerator[Any, None]:
    """
    分析针对疾病和PDB结构，理想配体分子应具备哪些要求，以流式方式逐个返回分析结果。
    
    Args:
        disease: 疾病名称
        top_pdbs: 排名靠前的PDB信息列表
        
    Returns:
        生成器，产生配体需求分析的中间结果和最终结果
    """
    api_model = APIModel()
    results = []
    
    async def analyze_ligand_requirements(disease, pdb_info) -> AsyncGenerator[Any, None]:
        """
        分析针对疾病和PDB结构，理想配体分子应具备哪些要求。
        """
        messages = [
            {"role": "system", "content": "分析针对特定疾病，PDB结构的理想配体分子应具备的化学和生物学性质。"},
            {"role": "user", "content": f"疾病：{disease}\nPDB编号：{pdb_info['pdb_id']}\n结构简介：{pdb_info['description']}\n请分析针对该疾病，这个PDB结构的理想配体分子应具备哪些化学和生物学性质？请使用中文简明列出主要要求。"}
        ]
        try:
            result = await api_model.parse_structured_output(
                messages=messages,
                response_model=LigandRequirements,
                temperature=0.7
            )
            return result.requirements
        except Exception as e:
            return f"解析配体需求失败: {str(e)}"
    
    # 创建所有PDB分析任务
    tasks = [analyze_ligand_requirements(disease, pdb_info) for pdb_info in top_pdbs]
    
    # 使用as_completed并行执行任务，并在每个任务完成时立即返回结果
    for future in asyncio.as_completed(tasks):
        result = await future
        results.append(result)
        # 实时返回单个PDB的分析结果
        yield {
            'status': 'partial',
            'result': result
        }
    
    yield {
        'status': 'final',
        'all_results': results
    }

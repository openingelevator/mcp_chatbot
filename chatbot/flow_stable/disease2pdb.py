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


async def analyze_pdbs_with_llm_stream(pdb_ids, disease) -> AsyncGenerator[Any, None]:
    """ 
    对每个PDB编号，获取简介并用大模型分析打分，以流式方式逐个返回分析结果。
    
    Args:
        pdb_ids: PDB编号列表
        disease: 疾病名称
        
    Returns:
        生成器，产生PDB分析的中间结果和最终结果
    """
    api_model = APIModel()
    # 批量获取摘要
    abstracts = await get_abstracts_for_pdbs(pdb_ids)
    pdb_infos = []
    
    # 串行处理每个PDB的分析，并流式返回结果
    for pdb_id, desc in abstracts:
        messages = [
            {"role": "system", "content": "请分析PDB结构与疾病的相关性，并给出有效性评分。"},
            {"role": "user", "content": f"已知疾病：{disease}\nPDB编号：{pdb_id}\n结构简介：{desc}\n请分析该PDB结构与该疾病的相关性，并给出0-100的有效性评分，简要说明理由。使用中文回答"}
        ]
        
        try:
            # 使用流式输出
            result = ""
            async for chunk in api_model.parse_structured_output_stream(
                messages=messages,
                response_model=TargetAnalysisResult,
                temperature=0.3
            ):
                result += chunk
                yield chunk
            
            result = json_repair.loads(result)
            result = TargetAnalysisResult(score=result["score"], reason=result["reason"])
            final_result = {
                'status': 'complete',
                'pdb_id': pdb_id,
                'description': desc,
                'score': result.score,
                'reason': result.reason
            }
            
            pdb_infos.append(final_result)
            
        except Exception as e:
            yield {
                'status': 'error',
                "error": str(e)
            }
    
    # 分析完所有PDB后，返回按分数排序的前三个结果
    pdb_infos.sort(key=lambda x: x['score'], reverse=True)
    top_results = pdb_infos[:3]
    
    # 最后一次产生排序后的前三个结果
    yield {
        'status': 'final',
        'top_results': top_results
    }


async def analyze_ligand_requirements_with_llm_stream(disease, top_pdbs) -> AsyncGenerator[Any, None]:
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
    
    # 串行处理每个PDB的配体需求分析
    for idx, pdb_info in enumerate(top_pdbs):
        pdb_id = pdb_info['pdb_id']
        description = pdb_info['description']
        
        messages = [
            {"role": "system", "content": "分析针对特定疾病，PDB结构的理想配体分子应具备的化学和生物学性质。"},
            {"role": "user", "content": f"疾病：{disease}\nPDB编号：{pdb_id}\n结构简介：{description}\n请分析针对该疾病，这个PDB结构的理想配体分子应具备哪些化学和生物学性质？请简明列出主要要求。使用中文回答"}
        ]
        
        try:
            # 使用流式输出
            result = ""
            async for chunk in api_model.parse_structured_output_stream(
                messages=messages,
                response_model=LigandRequirements,
                temperature=0.3
            ):
                result += chunk
                yield chunk
            
            result = json_repair.loads(result)
            result = LigandRequirements(requirements=result["requirements"])
           
            results.append({
                'pdb_id': pdb_id,
                'requirements': result.requirements
            })
            
        except Exception as e:
            yield {
                'status': 'error',
                "error": str(e)
            }
    
    # 最后一次产生所有结果的汇总
    yield {
        'status': 'final',
        'all_results': results
    }

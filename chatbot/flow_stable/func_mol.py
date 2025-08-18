import httpx
from typing import Dict, Any
import random

from loguru import logger
from chatbot.flow_stable.api_model import APIModel
from pydantic import BaseModel
import asyncio

# 定义最佳分子模型
class BestMolecule(BaseModel):
    smiles: str
    match_reason: str

async def query_similar_molecules(molecule_requirements) -> Dict[str, Any]:
    """查询与示例分子相似的分子"""
    example_smiles = molecule_requirements["example_smiles"]
    logger.info(f"正在查询与{example_smiles}相似的分子...")
    async with httpx.AsyncClient() as client:
        try:
            # 调用批量查询API
            response = await client.post(
                "http://101.126.67.113:8011/batch_query_similar_molecules",
                json={"smiles": [example_smiles], "k": 50}
            )
            response.raise_for_status()
            result = response.json()
            
            # 提取所有分子SMILES并返回列表
            molecules = []
            if "results" in result:
                for query_smiles, similar_mols in result["results"].items():
                    for mol in similar_mols:
                        molecules.append(mol["smiles"])
            
            logger.info(f"查询到{len(molecules)}个相似分子")
            return molecules
        except Exception as e:
            logger.error(f"批量查询相似分子时出错: {str(e)}")
            return {"error": f"批量查询相似分子时出错: {str(e)}"}
        
async def filter_molecules(molecule_requirements, similar_molecules) -> Dict[str, Any]:
    """从相似分子中筛选符合要求的分子"""
    logger.info("从相似分子中筛选符合要求的分子")
    llm = APIModel()
    molecules_list = similar_molecules
    
    if not molecules_list:
        logger.error("筛选分子时出错，分子列表为空")
        return {"error": "筛选分子时出错，分子列表为空"}
    
    if isinstance(molecules_list, dict) and molecules_list.get("error"):
        logger.error(f"筛选分子时出错: {molecules_list.get('error')}")
        return {"error": f"筛选分子时出错: {molecules_list.get('error')}"}
    
    # 参数设置
    num_groups = 10
    group_size = 5
    
    # 去重
    unique_molecules = list(set(molecules_list))
    logger.info(f"共有{len(unique_molecules)}个唯一分子")
    
    # 如果分子数量不足，调整组数
    total_needed = num_groups * group_size
    if len(unique_molecules) < total_needed:
        possible_groups = len(unique_molecules) // group_size
        if possible_groups == 0:
            return {"error": "分子数量不足，无法进行筛选"}
        num_groups = possible_groups
        logger.info(f"分子数量不足，调整为{num_groups}组")
    
    # 随机抽样
    random.shuffle(unique_molecules)
    groups = []
    for i in range(num_groups):
        start_idx = i * group_size
        end_idx = start_idx + group_size
        groups.append(unique_molecules[start_idx:end_idx])
    
    # 构建批量处理的消息列表
    messages_batch = []
    for group in groups:
        messages = [
            {"role": "system", "content": "你是一个有机光伏分子专家，需要根据给定的要求筛选最合适的分子。"},
            {"role": "user", "content": f"""
            请根据以下有机光伏分子需求，从给定的分子SMILES列表中筛选出1个最符合要求的分子。
            
            需求描述: {molecule_requirements["description"]}
            
            分子SMILES列表:
            {', '.join(group)}
            
            请分析每个分子的结构特征，预测其性质是否符合需求。选择1个最符合要求的分子，
            请提供以下JSON格式输出:
            {{
                "smiles": "最符合要求的分子SMILES",
                "match_reason": "详细解释为什么该分子最符合要求"
            }}
            
            如果没有符合要求的分子，请返回:
            {{
                "smiles": "",
                "match_reason": "没有找到符合要求的分子"
            }}
            """}
        ]
        messages_batch.append(messages)
    
    try:
        # 使用批量处理功能
        results = await llm.batch_parse_structured_output(
            messages_batch=messages_batch,
            response_model=BestMolecule,
            temperature=0
        )
        
        # 处理结果
        selected_results = []
        for group_idx, result in enumerate(results):
            if result and result.smiles:
                selected_results.append({
                    "smiles": result.smiles,
                    "match_reason": result.match_reason
                })
        
        # 整理最终结果
        final_result = {
            "selected_molecules": selected_results
        }
        logger.info(f"分子筛选完成")
        return final_result
        
    except Exception as e:
        logger.error(f"批量处理时出错: {str(e)}")
        return {"error": f"批量筛选分子时出错: {str(e)}"}
    

async def moltransformer_generation(filtered_molecules) -> Dict[str, Any]:
    """使用MolTransformer生成新分子"""
    logger.info('使用MolTransformer生成新分子')
    import time
    start = time.time()
    
    if isinstance(filtered_molecules, dict) and filtered_molecules.get("error"):
        logger.error(f"生成分子时出错: {filtered_molecules.get('error')}")
        return {"error": f"生成分子时出错: {filtered_molecules.get('error')}"}
    
    selected_molecules = filtered_molecules["selected_molecules"]
    if not selected_molecules:
        logger.error("生成分子时出错，分子列表为空")
        return {"error": "生成分子时出错，分子列表为空"}
    
    smiles_list = [m["smiles"] for m in selected_molecules]

    url = "http://101.126.67.113:8444/moltrans"

    # 定义异步请求函数
    async def post_query(smile: str):
        async with httpx.AsyncClient(timeout=600.0) as client:
            try:
                response = await client.post(url, json={"query": smile})
                response.raise_for_status()
                return {"input": smile, "result": response.json()}
            except Exception as e:
                logger.error(f"生成分子时出错: {str(e)}")
                return {"input": smile, "error": str(e)}

    limited_smiles = smiles_list[:2]

    # 创建任务
    tasks = [post_query(smile) for smile in limited_smiles]
    results = await asyncio.gather(*tasks)
    logger.info(f'mol_transformer:{results}')
    # 整理生成的分子结果
    generated = []
    for item in results:
        if "result" in item:
            # 你可以根据返回的实际结构调整解析方式
            generated.append({
                "input_smiles": item["input"],
                "generated": item["result"]["generated_smiles"]  # 假设结果是生成的 SMILES 列表
            })
        else:
            generated.append({
                "input_smiles": item["input"],
                "error": item["error"]
            })

    # 返回更新后的 state
    end = time.time()
    
    logger.info(f"MolTransformer生成{len(generated)}个新分子完成，生成耗时: {end - start:.2f}秒")
    return generated
    
async def edit_molecules(generated) -> Dict[str, Any]:
    """编辑生成的分子以优化其性质，跳过非法 token，支持结果去重"""
    logger.info('编辑生成的分子以优化其性质')
    import re
    
    if not generated:
        logger.error("编辑分子时出错，分子列表为空")
        return {"error": "编辑分子时出错，分子列表为空"}
    
    if isinstance(generated, dict) and generated.get("error"):
        logger.error(f"编辑分子时出错: {generated.get('error')}")
        return {"error": f"编辑分子时出错: {generated.get('error')}"}

    ALLOWED_TOKENS = {
        "<pad>", "$", "^", "#", "(", ")", "-", "1", "2", "3", "4", "5", "6", "7", "8", "9", "=",
        "Br", "C", "Cl", "F", "N", "O", "S", "[*]", "[N+]", "[N-]", "[N]", "[O-]", "[O]",
        "[S+]", "[n+]", "[nH]", "[s+]", "c", "n", "o", "s"
    }

    # 正则模式：优先匹配最长合法 token（如 [N+], Cl, Br 等）
    TOKEN_REGEX = re.compile(
        r"\[\*\]|\[N\+\]|\[N-\]|\[N\]|\[O-\]|\[O\]|\[S\+\]|\[n\+\]|\[nH\]|\[s\+\]|Br|Cl|"
        r"[A-Za-z]|\d|=|\#|\(|\)|\-|\^|\$"
    )

    def is_valid_smiles(smile: str) -> bool:
        tokens = TOKEN_REGEX.findall(smile)
        for tok in tokens:
            if tok not in ALLOWED_TOKENS:
                return False
        return True
    
    import time
    start = time.time()
    all_generated_smiles = []

    # 展平所有 SMILES
    for entry in generated:
        all_generated_smiles.extend(entry.get("generated", []))

    if not all_generated_smiles:
        logger.error("编辑分子时出错，生成的分子列表为空")
        return {"error": "编辑分子时出错，生成的分子列表为空"}
    
    # 过滤掉含非法 token 的 SMILES
    valid_smiles = [smile for smile in all_generated_smiles if is_valid_smiles(smile)]

    # 如果所有都非法，直接返回原始展开的分子列表
    edited_molecules = []
    if not valid_smiles:
        logger.error("⚠️ 所有 SMILES 都包含不被支持的 token（如 %10），返回原始分子")
        for smile in all_generated_smiles[:5]:
            edited_molecules.append(smile)
    else:
        # 限制数量
        limit = 5
        limited_smiles = valid_smiles[:limit]
        # 异步请求定义
        async def post_to_libinvent(smile: str):
            url = "http://101.126.67.113:8444/libinvent"
            async with httpx.AsyncClient(timeout=30.0) as client:
                try:
                    t0 = time.time()
                    response = await client.post(url, json={"smile": smile})
                    response.raise_for_status()
                    duration = time.time() - t0
                    return {
                        "input_smiles": smile,
                        "result": response.json(),
                        "response_time": duration
                    }
                except Exception as e:
                    logger.error(f"编辑分子时出错: {str(e)}")
                    return {
                        "input_smiles": smile,
                        "error": str(e)
                    }

        # 执行请求
        tasks = [post_to_libinvent(smile) for smile in limited_smiles]
        results = await asyncio.gather(*tasks)
        # logger.info(f"编辑中间结果: {results}")
        end = time.time()
        logger.info(f"edit_molecules 运行时间: {end - start:.2f} 秒")

        # 去重处理：以 result 的 str 形式做唯一性判断
        seen = set()

        for item in results:
            smiles_dict = item.get("result", {}).get("smiles", {})

            if not isinstance(smiles_dict, dict) or not smiles_dict:
                continue

            for smile in smiles_dict.keys():
                if smile not in seen:
                    edited_molecules.append(smile)
                    seen.add(smile)
        logger.info(f"分子编辑完成，共 {len(edited_molecules)} 个分子")
    return edited_molecules[:100]

async def predict_and_select_molecules(edited_molecules) -> Dict[str, Any]:
    """调用性质预测API并选择最优分子"""
    if not edited_molecules:
        logger.error("预测分子性质时出错，分子列表为空")
        return {"error": "预测分子性质时出错，分子列表为空"}

    logger.info(f"🔍 正在预测 {len(edited_molecules)} 个分子的性质...")

    # 调用API
    url = "http://101.126.67.113:8010/predict"
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(url, json={"smiles": edited_molecules})
            response.raise_for_status()
            prediction_results = response.json()
    except Exception as e:
        logger.error(f"❌ 性质预测请求失败: {e}")
        return {"error": f"性质预测请求失败: {e}"}

    logger.info(f"✅ API 返回 {len(prediction_results)} 条结果")

    # 加权评分计算
    def score(mol: Dict[str, Any]) -> float:
        try:
            transition_energy = mol.get("S₀ → S₁ Transition Energy Prediction", 0)
            homo_lumo_gap = mol.get("HOMO-LUMO Gap Prediction", 0)
            electron_re = mol.get("Electron Reorganization Energy", 1)
            hole_re = mol.get("Hole Reorganization Energy", 1)

            # 假设目标跃迁能量为 2.5 eV，越接近越好
            transition_score = 1 - abs(transition_energy - 2.5) / 2.5  # 范围 [0, 1]
            homo_lumo_score = homo_lumo_gap / 5.0                      # 范围 [0, 1] 假设最大为5
            electron_score = 1 - electron_re / 1.0                     # 越小越好
            hole_score = 1 - hole_re / 1.0                             # 越小越好

            return (
                0.3 * transition_score +
                0.3 * homo_lumo_score +
                0.2 * electron_score +
                0.2 * hole_score
            )
        except Exception as e:
            logger.error(f"❌ 分子评分失败: {e}")
            return 0.0

    # 评分并排序
    for mol in prediction_results:
        mol["score"] = score(mol)

    top_molecules = sorted(prediction_results, key=lambda x: x["score"], reverse=True)[:10]

    # 构建返回格式
    selected = []
    for mol in top_molecules:
        selected.append({
            "SMILES": mol["SMILES"],
            "S₀ → S₁ 跃迁能量": f"{mol['S₀ → S₁ Transition Energy Prediction']:.2f}",
            "HOMO-LUMO能隙": f"{mol['HOMO-LUMO Gap Prediction']:.2f}",
            "电子重组能": f"{mol['Electron Reorganization Energy']:.2f}",
            "空穴重组能": f"{mol['Hole Reorganization Energy']:.2f}",
            "选择原因": "具有良好的电子结构和较低的重组能，综合得分靠前"
        })

    logger.info(f"已选择 {len(selected)} 个最优分子")
    return selected

async def optimize_molecules(selected_molecules) -> Dict[str, Any]:
    """优化选定的分子"""
    from collections import OrderedDict
    logger.info("开始进行分子优化")
    import time
    start = time.time()

    if not selected_molecules:
        logger.error("优化分子时出错，分子列表为空")
        return {"error": "优化分子时出错，分子列表为空"}
    
    if isinstance(selected_molecules, dict) and selected_molecules.get("error"):
        logger.error(f"优化分子时出错: {selected_molecules.get('error')}")
        return {"error": f"优化分子时出错: {selected_molecules.get('error')}"}

    logger.info(f"开始优化{len(selected_molecules)}个选定分子")

    # 提取 SMILES 列表
    smile_list = [molecule["SMILES"] for molecule in selected_molecules]

    # 调用优化 API
    url = "http://101.126.67.113:8444/reinvent_oce"
    payload = {
        "smile": smile_list,
        "k": 20
    }

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            response_json = response.json()
            top_k_smiles_dict = response_json.get("top_k_smiles", {})
            optimized_smiles = list(top_k_smiles_dict.keys())
            deduped_smiles = list(OrderedDict.fromkeys(top_k_smiles_dict.keys()))
            optimized_smiles = deduped_smiles[:5]
    except Exception as e:
        logger.error(f"[优化API出错] {e}")
        return {"error": f"优化分子时出错: {e}"}

    if not optimized_smiles:
        logger.error("⚠️ 无优化后分子可用")
        return {"error": "优化分子时出错，分子列表为空"}

    # 调用性质预测 API
    predict_url = "http://101.126.67.113:8010/predict"
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(predict_url, json={"smiles": optimized_smiles})
            response.raise_for_status()
            prediction_results = response.json()
    except Exception as e:
        logger.error(f"❌ 性质预测请求失败: {e}")
        return {"error": f"性质预测请求失败: {e}"}

    # 整理预测结果
    optimized_molecules = []
    for item in prediction_results:
        optimized_molecules.append({
            "SMILES": item.get("SMILES", ""),
            "S₀ → S₁ 跃迁能量": f"{item.get('S₀ → S₁ Transition Energy Prediction', 0.0):.2f}",
            "HOMO-LUMO能隙": f"{item.get('HOMO-LUMO Gap Prediction', 0.0):.2f}",
            "电子重组能": f"{item.get('Electron Reorganization Energy', 0.0):.2f}",
            "空穴重组能": f"{item.get('Hole Reorganization Energy', 0.0):.2f}",
            "优化方法": "通过 Reinvent-OCE 优化并预测性质"
        })

    # 构建优化后的分子结构（这里只取最多前5个）
    end = time.time()
    logger.info(f"⏱️ 分子优化运行时间: {end - start:.2f} 秒")
    logger.info(f"共优化出 {len(optimized_molecules)} 个分子结构")
    return optimized_molecules
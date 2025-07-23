import asyncio
from typing import List, Literal
from mcp.server.fastmcp import FastMCP
import xmlrpc
import xmlrpc.client
from utils import http_request
from shapely.geometry import Polygon

# Initialize FastMCP server
mcp = FastMCP("AI4S")

CREATE_URL = "http://101.126.67.113:7893/admet/sync_mcp_admet_predict"


@mcp.tool()
async def get_smiles_pk_result_sync(
    smiles: str, dose: float, route: Literal["i.v.", "p.o."]
):
    """
    Predicts pharmacokinetic (PK) properties and concentration-time curve for a given molecule.

    Args:
        mole (dict): Molecular structure information
            - sdf (str, optional): SDF format string of the molecule (higher priority)
            - smiles (str, optional): SMILES string of the molecule
        dose (float): Dose value, must be greater than 0
        route (str): Administration route, either "i.v." (intravenous) or "p.o." (oral)

    Returns:
        dict: When successful, returns pk_result dictionary containing:
            - mole (dict): Original input molecular information
                - smiles (str): SMILES string
                - sdf (str): SDF string
            - dose (float): Input dose value
            - route (str): Input administration route
            - pk_result (dict): Prediction details:
                - model_version (str): Model version identifier
                - msg (str): Supplementary information
                - data (dict): PK prediction results:
                    - curve (dict): Concentration-time curve data
                        - times (list[float]): Time points
                        - concs (list[float]): Concentration values
                    - params (dict): PK parameters
                        - Vd (float): Volume of distribution
                        - Cmax (float): Maximum concentration reached in the blood after dosing
                        - Tmax (float): Time taken to reach the maximum concentration (C_max)
                        - Auclast (float): Area under the C-T curve with a final time of 24 h
                        - Aucinf (float): Area under the C-T curve extrapolated to infinity
                        - Cl (float): Clearance. In this case, the average clearance of a drug from the body
                        - T1_2 (float): Half-life, the time it takes for the drug concentration to reduce by half
                        - mrt (float): Mean residence time, the average time the drug stays in the body
        dict: When failed, returns error message object:
            - msg (str): Error message

    Note:
        - SDF format has higher priority than SMILES
    """

    url = "http://101.126.67.113:7893/pk/sync_mcp_pk_predict"
    if dose <= 0:
        return {"msg": "Dose must be greater than 0"}

    if route not in ["i.v.", "p.o."]:
        return {"msg": "Route must be either 'i.v.' or 'p.o.'"}

    try:
        request_data = {
            "mole": {
                "smiles": smiles,
                "sdf": "",
                # "sdf": sdf,  # Uncomment if SDF is available
            },
            "dose": dose,
            "route": route,
        }

        response = await http_request("post", url, json=request_data, timeout=180)

        if not response:
            return {"msg": "Request failed, no response"}

        result = response.json()
        if result.get("code") == 0:
            return result.get("data")
        else:
            return {"msg": result.get("msg", "Prediction failed")}

    except asyncio.TimeoutError:
        return {"msg": "Request timed out after 180 seconds"}
    except Exception as e:
        return {"msg": f"Request failed: {str(e)}"}


@mcp.tool()
async def get_toxscan_result_sync(smiles_list: List[str]) :
    """
    Batch predicts toxicity properties for a list of SMILES strings using Toxscan.
    
    Args:
        smiles_list (List[str]): List of SMILES strings to predict
        
    Returns:
        dict: When successful, returns list of toxicity prediction results, each containing:
            - SMILES (str): Original input SMILES
            - Rat oral LD50 (str): Rat oral lethal dose 50
            - LC50DM (str): 48h Daphnia magna LC50 (48-hour lethal concentration)
            - BCF (str): Bioconcentration factor
            - LC50 (str): 96h Fathead minnow LC50
            - IGC50 (str): 40h Tetrahymena pyriformis IGC50
            - Carcinogenicity (str): "YES" (toxic) or "NO"
            - Ames Mutagenicity (str): Ames test mutagenicity
            - Respiratory toxicity (str): Respiratory toxicity prediction
            - Eye irritation (str): Eye irritation prediction
            - Eye corrosion (str): Eye corrosion prediction
            - Cardiotoxicity1 (str): Cardiotoxicity at 1 μM
            - Cardiotoxicity10 (str): Cardiotoxicity at 10 μM
            - Cardiotoxicity30 (str): Cardiotoxicity at 30 μM
            - Cardiotoxicity5 (str): Cardiotoxicity at 5 μM
            - CYP1A2 (str): CYP1A2 inhibition
            - CYP2C19 (str): CYP2C19 inhibition
            - CYP2C9 (str): CYP2C9 inhibition
            - CYP2D6 (str): CYP2D6 inhibition
            - CYP3A4 (str): CYP3A4 inhibition
            - NR-AR (str): Nuclear Receptor Androgen Receptor
            - NR-AR-LBD (str): Nuclear Receptor Androgen Receptor Ligand Binding Domain
            - NR-AhR (str): Nuclear Receptor Aryl Hydrocarbon Receptor
            - NR-Aromatase (str): Nuclear Receptor Aromatase
            - NR-ER (str): Nuclear Receptor Estrogen Receptor
            - NR-ER-LBD (str): Nuclear Receptor Estrogen Receptor Ligand Binding Domain
            - NR-PPAR-gamma (str): Nuclear Receptor Peroxisome Proliferator-Activated Receptor Gamma
            - SR-ARE (str): Stress Response Antioxidant Response Element
            - SR-ATAD5 (str): Stress Response ATAD5
            - SR-HSE (str): Stress Response Heat Shock Element
            - SR-MMP (str): Stress Response Matrix Metalloproteinase
            - SR-p53 (str): Stress Response p53
            - Index (int): Index in the input list
        dict: When failed, returns error message object:
            - msg (str): Error message
    """
    if not smiles_list:
        return {
            "msg": "SMILES list cannot be empty"
        }
    url = 'http://101.126.67.113:7893/funmg_api/task_mcp_sync/toxscan'
    
    try:
        request_data = {
            "type": "smi",
            "content": smiles_list
        }
        
        response = await http_request(
            "post",
            url,
            json=request_data,
            timeout=180
        )
        
        if not response:
            return {
                "msg": "Request failed, no response"
            }
            
        result = response.json()
        if result.get("code") == 0:
            return result.get("data")
        else:
            return {
                "msg": result.get("msg", "Prediction failed")
            }
            
    except asyncio.TimeoutError:
        return {
            "msg": "Request timed out after 180 seconds"
        }
    except Exception as e:
        return {
            "msg": f"Request failed: {str(e)}"
        }

@mcp.tool()
async def get_smiles_admet_result(smiles: str):
    """
    input smiles, return admet result
    :param smiles: the string of smiles
    :return: the admet result
    """

    create_ret = await http_request(
        "post",
        CREATE_URL,
        json={"smiles": smiles},
    )
    if not create_ret:
            return {
                "msg": "Request failed, no response"
            }
        # 测了下，5s 以上
    return create_ret.json().get("data")


@mcp.tool()
async def get_electron_microscope_recognize(img_url: str):
    """
    input img url, return electron microscope recognize result
    :param img_url: the url of electron microscope image
    :return: A list of particle recognition results. Each particle result contains the following attributes:
        - category_id: Category ID of the particle.
        - polygon: List of coordinates representing the particle boundary.
        - score: Confidence score of the recognition.
        - is_edge: Whether the particle is at the edge.
        - is_overlay_occluded: Whether the particle is occluded by overlay.
        - is_scalebar_occluded: Whether the particle is occluded by the scale bar.
        - is_invalid: Whether the particle is invalid.
    """
    img = await http_request(
        "get",
        img_url,
    )
    if img:
        img_data = img.content

    filename = img_url.split("/")[-1]
    url = "http://101.126.75.25:8080"
    with xmlrpc.client.ServerProxy(
        url,
    ) as proxy:
        bin_img = xmlrpc.client.Binary(img_data)
        ret = proxy.run_single(bin_img, filename, "model_general", "GPU", False)
        recognize_results = ret.get("data")
        for i, particle in enumerate(recognize_results):
            points = [(point[0], point[1]) for point in particle.get('polygon')]
            poly = Polygon(points)
            simplified_poly = poly.simplify(tolerance=0.7)
            
            # 获取简化后点的坐标
            simplified_coords = list(simplified_poly.exterior.coords)[:-1]  # 移除重复的首尾点
            simplified_list = [[x, y] for x, y in simplified_coords]
            ret["data"][i]["polygon"] = simplified_list
            
        return ret


MULTI_DENOVO_URL = "http://101.126.67.113:8444/multi_denovo"
DENOVO_GENE_URL = "http://101.126.67.113:8444/denovo_gene"


@mcp.tool()
async def call_multi_denovo_api(index_list: List[str], n_samples: int = 1):
    """
    调用multi_denovo API生成分子SMILES
    :param index_list: 索引列表，例如 ["1a0q", "1a1q"]
    :param n_samples: 生成样本数量，默认为1
    """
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
            return response.json()
        else:
            return {"error": "multi_denovo API请求失败"}

    except Exception as e:
        return {"error": f"调用multi_denovo API时发生错误: {str(e)}"}


@mcp.tool()
async def call_denovo_gene_api(gene_list: List[str], n_samples: int = 1):
    """
    调用denovo_gene API
    :param gene_list: 索引列表，例如 ["CNR1", "IFNG"]
    :param n_samples: 生成样本数量，默认为1
    """
    try:
        request_data = {"gene_list": gene_list, "n_samples": n_samples}
        response = await http_request(
            "post",
            DENOVO_GENE_URL,
            json=request_data,
            headers={"Content-Type": "application/json"},
            timeout=1000,
        )

        if response:
            return response.json()
        else:
            return {"error": "denovo_gene API请求失败"}

    except Exception as e:
        return {"error": f"调用denovo_gene API时发生错误: {str(e)}"}


@mcp.tool()
async def search_by_smiles(smiles: str, k: int = 10, filter_ion: bool = True):
    """
    The input is the SMILES string of the target drug molecule to search for similar molecules, calling the API provided by api_server
    :param smiles: SMILES string
    :param k: Maximum number of results to return, default is 10
    :filter_ion: Remove molecules with ions, default is True
    :return: List of search results
    """
    try:
        url = "http://180.184.81.153:8021"
        search_url = f"{url}/mol_search/smiles"
        response = await http_request(
            "post",
            search_url,
            json={"smiles": smiles, "limit_num": k, "filter_ion": filter_ion},
        )

        if response:
            return response.json()
        return {"status": "error", "message": "API请求失败"}

    except Exception as e:
        return {"status": "error", "message": f"搜索处理错误: {str(e)}"}


@mcp.tool()
async def retrieve_pocket_from_smiles(smiles: str, k: int = 10):
    """
    Retrieve the PDB IDs of potential protein pockets that may bind to the input molecule based on its SMILES string.
    :param smiles: SMILES string of the drug molecule
    :param k: Number of matching pockets to return (default is 10)
    :return: List of matched pocket PDB IDs and their scores
    """
    url = "http://101.126.67.113:8020"
    try:
        url = f"{url}/retrieve_pocket_from_smiles"
        response = await http_request("post", url, json={"smiles": smiles, "k": k})
        if response:
            return response.json()
        return {"status": "error", "message": "请求失败"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
async def retrieve_molecules_from_pocket(pocket_name: str, k: int = 10):
    """
    Retrieve potential drug molecules that may bind to the input pocket (specified by its PDB ID).
    :param pocket_name: Name of the protein pocket
    :param k: Number of molecules to return (default is 10)
    :return: List of matched molecule names and their scores
    """
    url = "http://101.126.67.113:8020"
    try:
        url = f"{url}/retrieve_mol_from_pocket"
        response = await http_request(
            "post", url, json={"pocket_name": pocket_name, "k": k}
        )
        if response:
            return response.json()
        return {"status": "error", "message": "请求失败"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
async def retrieve_targets_from_disease(disease: str):
    """
    Enter the disease name to return potentially related targets.
    :param disease: Disease name (in English)
    :return: Matched disease name, matching score, list of targets
    """
    url = "http://101.126.67.113:8020"
    try:
        url = f"{url}/retrieve_target_from_disease"
        response = await http_request("post", url, json={"disease": disease})
        if response:
            return response.json()
        return {"status": "error", "message": "请求失败"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    mcp.run(transport="stdio")

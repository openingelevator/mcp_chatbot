import asyncio
import uuid
import time
from collections import deque
from typing import Optional, Dict, Any, Union, Literal, List
from mcp.server.fastmcp import FastMCP
import xmlrpc
import xmlrpc.client
from utils import http_request
from field_desc import ADMET_FIELD_DESCRIPTIONS
# Initialize FastMCP server
mcp = FastMCP("molecular_property_prediction")

REMOTE_HOST = "http://101.126.67.113:7893"
CREATE_URL = "http://101.126.67.113:7893/admet/submit_task"
COOKIE = "clientName=admet-uuid1725608984;appAccessKey=sk-9c6c20bbc96247879ebb932a231ce8ab"
GET_RET = "http://101.126.67.113:7893/admet/get_single_admet_result_by_smiles_index"
SYNC_PREDICT_URL = f"{REMOTE_HOST}/admet/sync_mcp_admet_predict"
SYNC_PK_PREDICT_URL = f"{REMOTE_HOST}/pk/sync_mcp_pk_predict"
SYNC_TOXSCAN_URL = f"{REMOTE_HOST}/funmg_api/task_mcp_sync/toxscan"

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
        json={"smiles_list": [smiles], "name": uuid.uuid4().hex},
        headers={"Cookie": COOKIE},
    )
    if create_ret:
        task_id = create_ret.json().get("data")
        print(f"task_id: {task_id}")
        # 测了下，5s 以上
        await asyncio.sleep(7)
        predict_ret = await http_request(
            "post",
            GET_RET,
            json={"smiles_index": 0, "task_id": task_id},
            headers={"Cookie": COOKIE},
        )
        if predict_ret:
            return predict_ret.json().get("data")
    return None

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
        - area: Area of the particle.
        - perimeter: Perimeter of the particle.
        - diameter: Equivalent diameter of the particle.
        - major_axis: Major axis length of the minimum bounding rectangle.
        - minor_axis: Minor axis length of the minimum bounding rectangle.
        - aspect_ratio: Aspect ratio (major_axis / minor_axis).
        - sphericity: Sphericity of the particle.
        - form_factor_AR: Shape factor A/R.
        - smoothness: Smoothness of the particle.
    """
    img = await http_request(
        "get",
        img_url,
    )
    if img:
        img_data = img.content

    filename = img_url.split("/")[-1]
    url = 'http://101.126.75.25:8080'
    with xmlrpc.client.ServerProxy(
        url,
    ) as proxy:
        bin_img = xmlrpc.client.Binary(img_data)
        ret = proxy.run_single(
            bin_img, filename, 'model_general', 'GPU', False
        )
        return ret

def docstring_parameter(*args):
    def decorator(func):
        func.__doc__ = func.__doc__.format(*args)
        return func
    return decorator
@mcp.tool()
@docstring_parameter(ADMET_FIELD_DESCRIPTIONS)
async def get_smiles_admet_result_sync(smiles: str) -> Dict[str, Any]:
    """
    Predicts 100+ ADMET properties for organic compounds with detailed pharmacodynamic/toxicological annotations.
    
    Args:
        smiles (str): SMILES string representing the molecular structure. 
            Example: "CC(=O)OC1=CC=CC=C1C(=O)O" (aspirin)
    
    Returns:
        dict: When successful, returns admet_result dictionary containing:
            - smiles (str): Original input SMILES
            - admet_result (dict): Prediction details:
                - model_version (str): Model version identifier
                - data (dict): Key-value pairs of 100+ ADMET properties, each containing:
                    - color (str): Visual indicator ('r'/'g'/'y' for risk level)
                    - value (float): Predicted numerical value
                - msg (str): Supplementary information
        dict: When failed (code=-1), returns error message object.
            - msg (str): error message
    
    Explaination of some molecular properties:
    {}
    """
    try:
        response = await http_request(
            "post",
            SYNC_PREDICT_URL,
            json={"smiles": smiles},
            timeout=180
        )
        
        if not response:
            return {
                "msg": "request failed, no response"
            }
            
        result = response.json()
        if result.get("code") == 0:
            return result.get("data")
        else:
            return result.get("msg")
    except asyncio.TimeoutError:
        return {
            "msg": "Request timed out after 180 seconds"
        }
    except Exception as e:
        return {
            "msg": f"request failed, {str(e)}"
        }

@mcp.tool()
async def get_smiles_pk_result_sync(
    mole: Dict[str, str],
    dose: float,
    route: Literal["i.v.", "p.o."]
) -> Dict[str, Any]:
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
    # 验证输入参数
    if not mole.get("sdf") and not mole.get("smiles"):
        return {
            "msg": "Either SDF or SMILES must be provided"
        }
    
    if dose <= 0:
        return {
            "msg": "Dose must be greater than 0"
        }
    
    if route not in ["i.v.", "p.o."]:
        return {
            "msg": "Route must be either 'i.v.' or 'p.o.'"
        }
    
    try:
        request_data = {
            "mole": mole,
            "dose": dose,
            "route": route
        }
        
        response = await http_request(
            "post",
            SYNC_PK_PREDICT_URL,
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
async def get_toxscan_result_sync(smiles_list: List[str]) -> Dict[str, Any]:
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
    
    try:
        request_data = {
            "type": "smi",
            "content": smiles_list
        }
        
        response = await http_request(
            "post",
            SYNC_TOXSCAN_URL,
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

if __name__ == "__main__":
    mcp.run(transport="stdio")

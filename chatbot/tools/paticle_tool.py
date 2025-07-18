import json
import os
from typing import List, Tuple, Dict, Any
from shapely import Polygon
import math
import cv2
import numpy as np
from chatbot.tools.base import BaseTool, ToolError, ToolResult

POLYGONS_DATA_BASE_PATH = "/internfs/zhengdaifeng/agent_app/mcp_chatbot/attachments/temp"

class ParticleTool(BaseTool):
    name: str = "get_particle_properties"
    description: str = "Get the properties of the particles"
    parameters: dict = {
        "type": "object",
        "properties": {
            "polygons_data_json_file": {
                "type": "string",
                "description": "The json file path of the polygons data"
            },
            "properties_to_calculate": {
                "type": "array",
                "description": "The properties of the particle to calculate",
                "items": {
                    "type": "string",
                    "enum": ["area", "perimeter", "diameter", "major_axis", "minor_axis", "aspect_ratio", "sphericity", "form_factor_AR", "smoothness"],
                },
            },
        },
        "required": ["polygons_data_json_file", "properties_to_calculate"],
    }
    
    async def execute(
        self,
        polygons_data_json_file: str,
        properties_to_calculate: List[str],
    ) -> ToolResult:
        """根据提供的多边形计算指定的粒子属性"""
        try:
            with open(os.path.join(POLYGONS_DATA_BASE_PATH, polygons_data_json_file), "r") as f:
                polygons_data = json.load(f)
            polygons = [particle.get("polygon") for particle in polygons_data.get("data")]
            scale_bar = polygons_data.get("scalebar")
            if scale_bar.get("value"):
                scale_value = scale_bar.get("width")/scale_bar.get("value")
            else:
                scale_value = 1
            scale_bar_dict = {
                "unit": scale_bar.get("unit") if scale_bar.get("unit") is not None else "",
                "value": scale_value
            }
            results = []
            for i, polygon in enumerate(polygons):
                result = self._get_particle(
                    polygon,
                    properties_to_calculate,
                    scale_bar_dict
                )
                results.append(result)
                
            return ToolResult(output={"particle_properties": results, "success": True})
        except Exception as e:
            return ToolResult(output={"error": str(e), "success": False})
    
    def _get_particle(
        self,
        polygon: List[Tuple[float, float]],
        properties_to_calculate: List[str],
        scale_bar: Dict[str, Any]
    ) -> Dict[str, Any]:
        """计算单个粒子的属性"""
        poly = Polygon(polygon)
        result = {}
        # 只计算用户请求的属性 
        if "area" in properties_to_calculate:
            result["area"] = {"value": poly.area/(scale_bar["value"]*scale_bar["value"]), "unit": scale_bar["unit"] + " * " + scale_bar["unit"]}
            
        if "perimeter" in properties_to_calculate:
            result["perimeter"] = {"value": poly.length/(scale_bar["value"]), "unit": scale_bar["unit"]}
            
        if "diameter" in properties_to_calculate:
            area = poly.area
            diameter = 2 * math.sqrt(area / math.pi)
            result["diameter"] = {
                "value": diameter/scale_bar["value"],
                "unit": scale_bar["unit"]
            }
            
        if "sphericity" in properties_to_calculate:
            area = poly.area
            perimeter = poly.length
            result["sphericity"] = (4 * math.pi * area) / (perimeter**2)
            
        if "form_factor_AR" in properties_to_calculate:
            if "sphericity" not in result:
                area = poly.area
                perimeter = poly.length
                sphericity = (4 * math.pi * area) / (perimeter**2)
            else:
                sphericity = result["sphericity"]
            result["form_factor_AR"] = (1 / sphericity) if sphericity > 0 else 0
            
        contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
        if any(prop in properties_to_calculate for prop in ["major_axis", "minor_axis", "aspect_ratio"]):
            rotRect = cv2.minAreaRect(contour)  # type: ignore
            
            if "major_axis" in properties_to_calculate:
                major_axis = max(rotRect[1][0], rotRect[1][1])
                result["major_axis"] = {
                    "value": major_axis/scale_bar["value"],
                    "unit": scale_bar["unit"]
                }
                
            if "minor_axis" in properties_to_calculate:
                minor_axis = min(rotRect[1][0], rotRect[1][1])
                result["minor_axis"] = {
                    "value": minor_axis/scale_bar["value"],
                    "unit": scale_bar["unit"]
                }
                
            if "aspect_ratio" in properties_to_calculate:
                result["aspect_ratio"] = max(rotRect[1][0], rotRect[1][1]) / min(rotRect[1][0], rotRect[1][1]) if min(rotRect[1][0], rotRect[1][1]) > 0 else 0
        
        if "smoothness" in properties_to_calculate:
            try:
                fitEllipse = cv2.fitEllipse(contour)  # type: ignore
                a = fitEllipse[1][0]
                b = fitEllipse[1][1]
                circumference = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
                perimeter = poly.length if "perimeter" not in result else result["perimeter"]
                result["smoothness"] = perimeter / circumference if circumference > 0 else 0
            except Exception:
                # 如果拟合椭圆失败，设置为0
                result["smoothness"] = 0
                
        return result
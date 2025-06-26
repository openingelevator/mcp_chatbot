from typing import Dict, Any
import cv2
import numpy as np
from sqlmodel import Session
import os
from pathlib import Path
from loguru import logger
import json

from utils.database import get_session_context
from files.services.file_service import FileService
from files.models.file_model import File


def get_electron_microscope_report(src_file_name: str, recognize_result: Dict[str, Any]):
    """根据识别结果在原图像的粒子上绘制不同类别的封闭多边形，并生成统计信息"""
    try:
        # 处理可能的URL格式
        if src_file_name.startswith('http'):
            # 从URL中提取文件名
            src_file_name = src_file_name.split('/')[-1]
        
        # 获取数据库会话
        session = get_session_context()
        file_service = FileService(session)
        
        # 通过文件名获取文件信息
        file_info = file_service.get_file_by_filename(src_file_name)
        
        if not file_info:
            logger.error(f"找不到文件: {src_file_name}")
            return {"error": f"找不到文件: {src_file_name}"}
        
        # 检查文件是否存在
        if not os.path.exists(file_info.file_path):
            logger.error(f"文件不存在于磁盘: {file_info.file_path}")
            return {"error": f"文件不存在于磁盘: {file_info.file_path}"}
        
        # 读取图像
        image = cv2.imread(str(file_info.file_path))
        if image is None:
            logger.error(f"无法读取图像: {file_info.file_path}")
            return {"error": f"无法读取图像: {file_info.file_path}"}
        
        # 创建结果图像（原图的副本）
        result_image = image.copy()
        
        # 定义颜色映射（根据category_id分配不同颜色）
        colors = {
            0: (144, 238, 144),  # 浅绿色
            1: (230, 190, 255),  # 浅紫色
            2: (135, 206, 250),  # 浅蓝色
            3: (255, 222, 173),  # 浅橙色
            4: (216, 191, 216),  # 蓟色
            5: (173, 216, 230),  # 浅天蓝色
        }
        
        # 创建一个与原图相同大小的透明覆盖层
        overlay = image.copy()
        
        # 统计信息
        # 创建统计指标模板
        metric_template = {
            "min": 0,
            "max": 0,
            "avg": 0,
            "std": 0,
            "p0": 0,
            "p10": 0,
            "p50": 0,
            "p90": 0,
            "p100": 0
        }
        
        stats = {
            "total_particles": 0,
            "edge_particles": 0,
            "valid_particles": 0,
            "by_category": {},
            "area": metric_template.copy(),
            "perimeter": metric_template.copy(),
            "diameter": metric_template.copy(),
            "major_axis": metric_template.copy(),
            "minor_axis": metric_template.copy(),
            "aspect_ratio": metric_template.copy(),
            "sphericity": metric_template.copy(),
            "form_factor_AR": metric_template.copy(),
            "smoothness": metric_template.copy()
        }
        
        # 用于收集数据的列表
        areas = []
        aspect_ratios = []
        sphericities = []
        perimeters = []
        diameters = []
        major_axes = []
        minor_axes = []
        form_factor_ARs = []
        smoothnesss = []
        # 处理识别结果中的每个粒子
        if "data" in recognize_result:
            particles = recognize_result["data"]
            stats["total_particles"] = len(particles)
            
            for particle in particles:
                # 获取粒子信息
                category_id = particle.get("category_id", 0)
                polygon = particle.get("polygon", [])
                is_edge = particle.get("is_edge", False)
                is_invalid = particle.get("is_invalid", False)
                area = particle.get("area", 0)
                aspect_ratio = particle.get("aspect_ratio", 1.0)
                sphericity = particle.get("sphericity", 0)
                perimeter = particle.get("perimeter", 0)
                diameter = particle.get("diameter", 0)
                major_axis = particle.get("major_axis", 0)
                minor_axis = particle.get("minor_axis", 0)
                form_factor_AR = particle.get("form_factor_AR", 0)
                smoothness = particle.get("smoothness", 0)
                
                # 更新类别统计
                if category_id not in stats["by_category"]:
                    stats["by_category"][category_id] = 0
                stats["by_category"][category_id] += 1
                
                # 更新边缘粒子统计
                if is_edge:
                    stats["edge_particles"] += 1
                
                # 更新有效粒子统计并收集数据
                if not is_invalid:
                    stats["valid_particles"] += 1
                    areas.append(area)
                    aspect_ratios.append(aspect_ratio)
                    sphericities.append(sphericity)
                    perimeters.append(perimeter)
                    diameters.append(diameter)
                    major_axes.append(major_axis)
                    minor_axes.append(minor_axis)
                    form_factor_ARs.append(form_factor_AR)
                    smoothnesss.append(smoothness)
                # 绘制多边形
                if polygon:
                    # 将多边形点转换为numpy数组
                    pts = np.array(polygon, np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    
                    # 获取颜色（默认为绿色）
                    color = colors.get(category_id, (0, 255, 0))
                    
                    thickness = 1
                    
                    cv2.polylines(result_image, [pts], True, color, thickness, cv2.LINE_AA)
                    
                    # 使用半透明填充
                    alpha = 0.3  # 透明度 (0-1)，值越小越透明
                    # 在覆盖层上填充多边形
                    cv2.fillPoly(overlay, [pts], color, cv2.LINE_AA)
                    
                    # 如果是无效粒子，使用红色半透明填充
                    if is_invalid:
                        cv2.fillPoly(overlay, [pts], (0, 0, 255), cv2.LINE_AA)
        
        # 将覆盖层与结果图像混合
        cv2.addWeighted(overlay, 0.3, result_image, 0.7, 0, result_image)
        
        # 计算统计指标
        def calculate_stats(data_list, stat_dict):
            """计算给定数据列表的统计指标"""
            if not data_list:
                return
                
            stat_dict["min"] = np.min(data_list)
            stat_dict["max"] = np.max(data_list)
            stat_dict["avg"] = np.mean(data_list)
            stat_dict["p0"] = np.min(data_list)
            stat_dict["p100"] = np.max(data_list)
            
            if len(data_list) > 1:
                stat_dict["std"] = np.std(data_list, ddof=1)
                percentiles = np.percentile(data_list, [10, 50, 90])
                stat_dict["p10"] = percentiles[0]
                stat_dict["p50"] = percentiles[1]
                stat_dict["p90"] = percentiles[2]
        
        # 应用统计计算
        calculate_stats(areas, stats["area"])
        calculate_stats(aspect_ratios, stats["aspect_ratio"])
        calculate_stats(sphericities, stats["sphericity"])
        calculate_stats(perimeters, stats["perimeter"])
        calculate_stats(diameters, stats["diameter"])
        calculate_stats(major_axes, stats["major_axis"])
        calculate_stats(minor_axes, stats["minor_axis"])
        calculate_stats(form_factor_ARs, stats["form_factor_AR"])
        calculate_stats(smoothnesss, stats["smoothness"])
        
        # 保存结果图像
        output_dir = Path(file_info.file_path.replace(file_info.filename, ""))
        output_filename = f"report_{src_file_name}"
        output_path = output_dir / output_filename
        
        cv2.imwrite(str(output_path), result_image)
        
        # 保存结果图像到数据库
        report_file = File(
            filename=output_filename,
            original_filename=file_info.original_filename,
            file_path=str(output_path),
            file_size=os.path.getsize(output_path),
            mime_type=file_info.mime_type,
            file_type=file_info.file_type,
            session_id=file_info.session_id,
            user_id=file_info.user_id
        )
        file_service.save_file(report_file)
        
        src_file_url = file_service.get_file_url(file_info.filename)
        report_file_url = file_service.get_file_url(report_file.filename)
        
        res = {
            "src_image_url": src_file_url,
            "report_image_url": report_file_url,
            "statistics": stats,
            "data_series": {
                "area": areas,
                "aspect_ratio": aspect_ratios,
                "sphericity": sphericities,
                "perimeter": perimeters,
                "diameter": diameters,
                "major_axis": major_axes,
                "minor_axis": minor_axes,
            }
        }
        return json.dumps(res)
        
    except Exception as e:
        logger.exception(f"处理电子显微镜图像时出错: {str(e)}")
        return {"error": f"处理失败: {str(e)}"}
    finally:
        if 'session' in locals():
            session.close()
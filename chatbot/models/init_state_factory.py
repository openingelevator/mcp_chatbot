from typing import Any, List
from chatbot.models.state import MoleculeWorkflowState, OPVWorkflowState, WorkflowState

class StateFactory:
    """状态工厂类，用于创建不同的初始状态"""
    
    @staticmethod
    def create_state(
        state_type: str, 
        session_id: str,
        history_messages: List[Any],
        user_input: str
    ):
        """创建状态对象"""
        match state_type:
            case "disease2mol_flow":
                return MoleculeWorkflowState(
                    user_input=user_input,
                    disease="",
                    pdbs_with_requirements=[],
                    pdbs_with_mols=[],
                    messages=history_messages,
                    iterations=0,
                    session_id=session_id,
                )
            case "opv_mol_flow":
                return OPVWorkflowState(
                    user_input=user_input,
                    molecule_requirements={},
                    similar_molecules=[],
                    filtered_molecules={},
                    predicted_properties=[],
                    selected_molecules=[],
                    generated_molecules=[],
                    optimized_molecules=[],
                    session_id=session_id,
                    iterations=0,
                    messages=history_messages,
                )
            case _:
                return WorkflowState(
                    messages=history_messages,
                    iterations=0,
                    session_id=session_id
                )
                
        
    
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========

import subprocess
import os


def state_infer(
    output_path: str,
    model_dir: str,
    checkpoint_path: str,
    adata_path: str,
    pert_col: str = "perturbation",
    embed_key: str = "X_hvg",
    # working_dir: Optional[str] = None
) -> str:
    """
    This function runs STATE model inference command 'state tx infer' to predict perturbations effects using a pre-trained STATE model.

    Args:
        output_path (str): Path for the output h5ad file containing predictions
        model_dir (str): Directory containing the trained STATE model
        checkpoint_path (str): Path to the model checkpoint file (.ckpt)
        adata_path (str): Path to input AnnData file (.h5ad) with perturbation data for inference
        pert_col (str): Perturbation column name in adata.obs
        embed_key (str): Key in adata.obsm containing gene embeddings

    Returns:
        str: Path to the generated output h5ad file or error message

    Example:
        >>> result = state_infer(
        ...     output_path="predictions.h5ad",
        ...     model_dir="/path/to/model/",
        ...     checkpoint_path="/path/to/model/checkpoints/final.ckpt",
        ...     adata_path="/path/to/test_data.h5ad"
        ... )
    """
    try:
        # Validate input paths
        if not os.path.exists(model_dir):
            return f"Error: Model directory does not exist: {model_dir}"

        if not os.path.exists(checkpoint_path):
            return f"Error: Checkpoint file does not exist: {checkpoint_path}"

        if not os.path.exists(adata_path):
            return f"Error: Input data file does not exist: {adata_path}"

        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")

        # Construct the command
        cmd = [
            "state",
            "tx",
            "infer",
            "--output",
            output_path,
            "--model_dir",
            model_dir,
            "--checkpoint",
            checkpoint_path,
            "--adata",
            adata_path,
            "--pert_col",
            pert_col,
            "--embed_key",
            embed_key,
        ]

        print(f"Running STATE inference command: {' '.join(cmd)}")

        # Change working directory if specified
        original_dir = None
        # if working_dir:
        #     original_dir = os.getcwd()
        #     os.chdir(working_dir)

        try:
            # Run the command
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=1200,  # 20 min timeout
            )

            print(
                f"Stdout: {result.stdout}\nSUCCESS: STATE inference completed. Output saved to: {output_path}"
            )
            return output_path

        except subprocess.CalledProcessError as e:
            return f"Error running STATE inference: {e}\nStdout: {e.stdout}\nStderr: {e.stderr}"
        except subprocess.TimeoutExpired:
            return "Error: STATE inference timed out after 20 mins"
        finally:
            # Restore original working directory
            if original_dir:
                os.chdir(original_dir)

    except Exception as e:
        return f"Unexpected error in state_infer: {str(e)}"


def state_predict(model_dir: str, checkpoint_file_name: str) -> str:
    """
    This function runs STATE model prediction command 'state tx predict' to predict perturbations effects AND evaluate performance using a pre-trained STATE model. The evaluation results will be saved in model_dir.

    Args:
        model_dir (str): the model directory containing this kind of file structures: model_dir/checkpoints/checkpointfile
        checkpoint_file_name (str): the model checkpoint file name in the model_dir, e.g. last.ckpt, final.ckpt etc

    Returns:
        str: Success message with output dir and files, or error message

    Example:
        Given file structure:
        out:
            dir1:
                checkpoints:
                - final.ckpt
        >>> result = state_predict(model_dir="out/dir1", checkpoint_file_name="final.ckpt")
    """
    # os.chdir("/scratch/local/ssd/kanglu/state")
    # print("Change working directory to:/scratch/local/ssd/kanglu/state")

    try:
        if not os.path.exists(model_dir):
            return f"Error: Model directory does not exist: {model_dir}"

        # Validate checkpoint path
        if not os.path.exists(
            os.path.join(model_dir, f"checkpoints/{checkpoint_file_name}")
        ):
            return f"Error: {model_dir} does not contain checkpoint file at path: {os.path.join(model_dir, f"checkpoints/{checkpoint_file_name}")}"

        # Construct the base command
        cmd = [
            "uv",
            "run",
            "state",
            "tx",
            "predict",
            "--output_dir",
            model_dir,
            "--checkpoint",
            checkpoint_file_name,
        ]

        print(f"Running STATE prediction command: {' '.join(cmd)}")

        # Change working directory if specified
        # original_dir = None
        # if working_dir:
        #     original_dir = os.getcwd()
        #     os.chdir(working_dir)

        try:
            print(
                "Change working directory to /scratch/local/ssd2/kanglu/state in subprocess"
            )
            # Run the command
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,  # 1 hour timeout for prediction + evaluation
                cwd="/scratch/local/ssd2/kanglu/state",
            )

            eval_output_dir = os.path.join(model_dir, f"eval_{checkpoint_file_name}")
            return f"Stdout: {result.stdout}\nSUCCESS: STATE prediction and evaluation completed. Results saved under the directory {eval_output_dir}, containing files: {', '.join(os.listdir(eval_output_dir))}."

        except subprocess.CalledProcessError as e:
            return f"Error running STATE prediction: {e}\nStdout: {e.stdout}\nStderr: {e.stderr}"
        except subprocess.TimeoutExpired:
            return "Error: STATE prediction timed out after 1 hour"
        finally:
            # Restore original working directory
            # if original_dir:
            #     os.chdir(original_dir)
            print(f"Current working dir: {os.getcwd()}")

    except Exception as e:
        return f"Unexpected error in state_predict: {str(e)}"


def check_state_installation() -> str:
    """
    Check if STATE is properly installed and accessible.

    Returns:
        str: Installation status message
    """
    try:
        subprocess.run(
            ["state", "--help"], capture_output=True, text=True, check=True, timeout=30
        )
        print("SUCCESS: STATE is properly installed and accessible")
    except subprocess.CalledProcessError as e:
        print(f"Error: STATE command failed: {e.stderr}")
    except FileNotFoundError:
        print(
            "Error: STATE is not installed or not in PATH. Please install STATE first."
        )
    except subprocess.TimeoutExpired:
        print("Error: STATE command timed out")
    except Exception as e:
        print(f"Unexpected error checking STATE installation: {str(e)}")


# def list_state_models(model_base_dir: str) -> str:
#     """
#     List available STATE model checkpoints in a directory.

#     Args:
#         model_base_dir (str): Base directory containing STATE model directories

#     Returns:
#         str: List of available models or error message
#     """
#     try:
#         if not os.path.exists(model_base_dir):
#             return f"Error: Model base directory does not exist: {model_base_dir}"

#         models = []
#         for item in os.listdir(model_base_dir):
#             item_path = os.path.join(model_base_dir, item)
#             print("item_path", item_path)
#             if os.path.isdir(item_path):
#                 # Look for checkpoint directory
#                 checkpoint_dir = os.path.join(item_path, "checkpoints")
#                 print("checkpoint_dir", checkpoint_dir)
#                 if os.path.exists(checkpoint_dir):
#                     checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.ckpt')]
#                     if checkpoint_files:
#                         models.append({
#                             'name': item,
#                             'path': item_path,
#                             'checkpoints': checkpoint_files
#                         })

#         if not models:
#             return f"No STATE models found in {model_base_dir}"

#         result = f"Found {len(models)} STATE models in {model_base_dir}:\n"
#         for model in models:
#             result += f"- {model['name']}: {model['path']}\n"
#             result += f"  Checkpoints: {', '.join(model['checkpoints'])}\n"

#         return result

#     except Exception as e:
#         return f"Error listing models: {str(e)}"


# if __name__ == "__main__":
# print(check_state_installation())

# predict_result = state_predict(
#     model_dir="/scratch/local/ssd2/kanglu/state/test_replogle_SE/zeroshot_data_rpe1-v2/",
#     checkpoint_file_name="final.ckpt"
# )
# print(predict_result)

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
"""GraspNet service monitoring dashboard (Streamlit + Open3D).

Launch:
  streamlit run monitor.py
"""

import traceback
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import open3d as o3d
import streamlit as st
from graspnetAPI import GraspGroup

from database import GraspNetDB

st.set_page_config(
    page_title="GraspNet Monitor",
    page_icon="🤖",
    layout="wide",
)


def _fmt_timestamp(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ts


def _fmt_status(status: str) -> str:
    if status == "completed":
        return "✅ completed"
    if status == "processing":
        return "🔄 processing"
    if status.startswith("failed"):
        return "❌ failed"
    return f"❓ {status}"


def _visualize(data_path: str) -> None:
    """Load a saved .npz file and display it with Open3D."""
    try:
        path = Path(data_path)
        if not path.exists():
            st.error(f"Data file not found: {data_path}")
            return

        with np.load(path) as data:
            if "points" not in data.files or "grasp_group" not in data.files:
                st.error("Data file is missing required fields.")
                return
            points = data["points"]
            colors = data["colors"]
            grasp_group_array = data["grasp_group"]

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points.astype(np.float32))

        if colors.size > 0:
            cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float32))
        elif len(points) > 0:
            default_color = np.tile(
                np.array([[0.4, 0.6, 0.8]], dtype=np.float32), (len(points), 1)
            )
            cloud.colors = o3d.utility.Vector3dVector(default_color)

        gg = GraspGroup(grasp_group_array)
        geometries = [cloud]
        if len(gg) > 0:
            gg = gg.nms()
            gg.sort_by_score()
            geometries.extend(gg[:10].to_open3d_geometry_list())
        o3d.visualization.draw_geometries(geometries)

    except Exception as exc:
        st.error(f"Failed to load point cloud: {exc}\n{traceback.format_exc()}")


def main():
    st.title("🤖 GraspNet Monitor")

    auto_refresh = st.checkbox("Auto-refresh every 5 s", value=True)
    if st.button("🔄 Refresh now"):
        st.rerun()

    db = GraspNetDB()

    st.header("Request history")
    requests = db.get_all_requests()

    if not requests:
        st.info("No requests recorded yet.")
    else:
        cols = st.columns([0.7, 1.6, 2.4, 1.0, 1.1, 1.0, 1.0])
        for label, col in zip(
            ["ID", "Timestamp", "Data path", "Status", "Time (s)", "Grasps", "Action"],
            cols,
        ):
            col.markdown(f"**{label}**")

        for req in requests:
            row = st.columns([0.7, 1.6, 2.4, 1.0, 1.1, 1.0, 1.0])
            row[0].write(req["id"])
            row[1].write(_fmt_timestamp(req["timestamp"]))
            row[2].write(req["data_path"])
            row[3].write(_fmt_status(req["status"]))
            row[4].write(
                f"{req['processing_time']:.2f}" if req["processing_time"] else "-"
            )
            row[5].write(req["num_grasps"] if req["num_grasps"] is not None else "-")

            if req["status"] == "completed" and req["visualization_path"]:
                if row[6].button("View", key=f"view_{req['id']}"):
                    _visualize(req["visualization_path"])
            elif req["status"] == "processing":
                row[6].write("⏳")
            elif req["status"].startswith("failed"):
                row[6].write("❌")
            else:
                row[6].write("-")

    if auto_refresh:
        time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    main()

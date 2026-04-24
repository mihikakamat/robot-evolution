import mujoco
from asi.unimal.unimal import UnimalSettings, HEAD
import matplotlib.pyplot as plt
import asi.unimal.file as fu
from pathlib import Path

def draw_unimal(msg: str, xml_path: Path, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    camera = mujoco._structs.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body(HEAD).id
    camera.distance = 3
    camera.azimuth = 0.
    camera.elevation = -30
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model)
    try:
        renderer.update_scene(data=data, camera=camera)
        frame = renderer.render()
        ax.set_title(msg)
        ax.imshow(frame)
    finally:
        # Always close the renderer to free memory
        renderer.close()

def draw_pop(uids: list[str], settings: UnimalSettings):
    for uid in uids:
        draw_unimal(uid, fu.id2path(uid, "xml", settings.out_dir))

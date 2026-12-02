TASKS = {
    "cloth": dict(
        datasets=["cloth"],
        grid=(64, 32, 64),
        x_range=(-0.35, 0.35),
        y_range=(-0.16, 0.26),
        z_range=(-0.09, 0.28),
        wrist_cams=[3, 4],
        tactile=True,
    ),
    "assembly": dict(
        datasets=["assembly"],
        grid=(64, 16, 64),
        x_range=(-0.34, 0.24),
        y_range=(-0.095, 0.12),
        z_range=(-0.085, 0.295),
        wrist_cams=[3],
        tactile=True,
    ),
    "pusht": dict(
        datasets=["pusht"],
        grid=(64, 64, 16),
        x_range=(-0.48, 0.38),
        y_range=(-0.37, 0.37),
        z_range=(-0.1, 0.2),
        wrist_cams=[3],
        tactile=False,
    ),
    "box": dict(
        datasets=["box"],
        grid=(64, 64, 32),
        x_range=(-0.48, 0.39),
        y_range=(-0.35, 0.37),
        z_range=(-0.09, 0.3),
        wrist_cams=[],
        tactile=False,
    ),
    # DROID, AUTOLab "put the orange cup in the black bowl" (research-cvg/droid-3dws-autolab, droid_autolab_cup_in_bowl).
    # Box and grid from the dataset's scene config (box_world, grid); camera 2 is the wrist camera.
    "droid_cup_bowl": dict(
        datasets=["droid_autolab_cup_in_bowl"],
        grid=(64, 64, 32),
        x_range=(-0.3027, 0.3027),
        y_range=(-0.3281, 0.3281),
        z_range=(-0.09, 0.36),
        wrist_cams=[2],
        tactile=False,
    ),
}

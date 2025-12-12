import os.path
import shutil

from scratch_49 import get_disparities

procdir = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/"
it = 0

for it in range(4):
    # take 2 well aligned images
    img1 = f"prj/2mpp/M185389034RE_map"
    if it == 0:
        img2 = f"prj/2mpp/M183030152RE_map"
    else:
        img2 = f"ia{it}_tst/M183030152RE_map"

    out = f"{procdir}img/disp_it{it}.png"
    prioridem = f"{procdir}ldem_4.tif"

    procdir_disp = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/disp/"
    if os.path.isdir(procdir_disp):
        shutil.rmtree(procdir_disp)
    os.mkdir(procdir_disp)

    tmplnks = [f"{procdir}disp/{img.split('/')[-1]}.tif" for img in [img1, img2]]
    for img, tmplnk in zip([img1, img2], tmplnks):
        if os.path.islink(tmplnk):
            os.remove(tmplnk)
        os.symlink(f"{procdir}{img}.tif", tmplnk)

    outpng = get_disparities(tmplnks[0], tmplnks[1], procdir_disp)
    shutil.move(outpng, out)

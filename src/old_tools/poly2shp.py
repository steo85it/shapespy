# import shapefile as shp
import fiona
import matplotlib.pyplot as plt
from shapely.geometry import mapping, Polygon

# from osgeo
from old_tools.gml2tiles import get_ring
from utils.proj_utils import project_coord

root = '/home/sberton2/tmp/RING/'
debug = True # False

# set projection to NP stereo for Mercury
crs_merc_np_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440e3 +b=2440e3 +no_defs'  # km, else for meters a*1000, b*1000

def process(tile_index, polygon=[]):

    if tile_index < 0:
        filename = root + f'out/clip_test.shp'

        print("## negative tile index, reading Polygon!!")
        print(polygon)
    else:
        filename = root + f'out/clip_{tile_index}.shp'

        ### write tile bounds to clip.gmt to cut dem map for SfS
        lat_bounds, lon_tiles_dict = get_ring()
        min_lon_tile, max_lon_tile = lon_tiles_dict[tile_index]
        lonlat_lst = [(x,y) for x in [min_lon_tile,max_lon_tile] for y in lat_bounds]
        proj_tile_poly = []
        for lonlat in lonlat_lst:
            proj_tile_poly.append(project_coord(input = lonlat, crs=crs_merc_np_stereo, inverse= False))
        polygon = Polygon(proj_tile_poly)
        print("## Tile polygon computed!")

    # write to shapefile
    # Define a polygon feature geometry with one attribute
    schema = {
        'geometry': 'Polygon',
        'properties': {'id': 'int'}
    }

    # Write a new Shapefile
    with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_merc_np_stereo) as c:
        ## If there are multiple geometries, put the "for" loop here
        c.write({
            'geometry': mapping(polygon),
            'properties': {'id': 123},
            'crs': crs_merc_np_stereo
        })
    print("## Tile polygon ESRI shapefile written to",filename)

    if debug:
        c = fiona.open(filename)
        print(c.crs)
        # print(c.bounds)
        pol = next(iter(c))

        print(pol)
        poly_data = pol["geometry"]["coordinates"]

        print(poly_data)
        import numpy as np
        verts = [xy for xy in poly_data[0][:-1]]
        center = np.mean(verts,axis=0)
        max = np.max(verts,axis=0)
        to_file = np.concatenate([center,max-center],axis=0)
        np.savetxt(f'{root}/out/clip.in', to_file, fmt='%6d')
        exit()
        # min = np.min(verts,axis=0)
        # print(center,max,min)
        # rect_xl = [[(x,y) for x in (min[0],max[0]) for y in (min[1],max[1])]]

        for shape in poly_data:
            # print(shape)
            x = [i[0] for i in shape]
            y = [i[1] for i in shape]
            plt.plot(x,y)

        # for shape in rect_xl:
        #     print(shape)
        #     x = [i[0] for i in shape]
        #     y = [i[1] for i in shape]
        #     plt.plot(x,y,'r')

        plt.scatter(center[0],center[1])
        plt.savefig(root+"tmp/test1.png")

if __name__ == '__main__':

    # Here's an example Shapely geometry
    poly = Polygon([
        (295524.97027783707, 170621.42114216532),
        (221485.96488940233, 127874.98145062038),
        (174421.05528469113, 187043.682056788),
        (232727.05882097944, 249569.21585569208)
    ])

    process(tile_index=-1, polygon=poly)
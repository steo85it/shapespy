import time

from old_tools import imgsel4tile, gml2tiles, img4pixels, poly2shp

if __name__ == '__main__':

    # tile = 10

    for tile in range(25)[:]:

        # extract image shapes from gml file (generated on pgda using img2poly),
        # assign each image to a tile
        print("## gml2tiles started for tile",tile,"...")
        start = time.time()
        gml2tiles.process(tile)
        end = time.time()
        print("## gml2tiles: ended after",end-start,'seconds')

        # assign a list of images, with info and coords, to each pixel in a tile
        print("## img4pixels started for tile",tile,"...")
        start = time.time()
        img4pixels.process(tile)
        end = time.time()
        print("## img4pixels: ended after",end-start,'seconds')

        # select best X images for SfS on the tile
        print("## imgsel4tile started for tile",tile,"...")
        start = time.time()
        imgsel4tile.process(tile, new_azi_per_pixel=False) #True)
        end = time.time()
        print("## imgsel4tile: ended after",end-start,'seconds')

        # write shapefile for tile polygon to crop DEM in pgda MB_prc/doAll.sh --> doSmooth --> summary
        print("## poly2shp started for tile",tile,"...")
        start = time.time()
        poly2shp.process(tile_index=tile)
        end = time.time()
        print("## poly2shp: ended after",end-start,'seconds')
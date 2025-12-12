import os
from multiprocessing.pool import ThreadPool
import requests
from examples.Lunar_SP.config import datadir

def download_url(url):
    """
    Download single url (missing destination?)
    Parameters
    ----------
    url: str

    Returns
    -------
    str
    """
    out = datadir
    # out = "proc/SKTC/lbl/"

    # print("downloading: ",url)
    # assumes that the last segment after the / represents the file name
    # if url is abc/xyz/file.txt, the file name will be file.txt
    file_name_start_pos = url.rfind("/") + 1
    file_name = url[file_name_start_pos:]

    # print(url, file_name)

    r = requests.get(url, stream=True)
    if r.status_code == requests.codes.ok:
        with open(out+file_name, 'wb') as f:
            for data in r:
                f.write(data)
    return url

def download_img(imglist, source_url, out):
    """
    Download list of images (parallel)
    Parameters
    ----------
    imglist: list/np.array of paths
    source_url: root of files to download
    """
    print("Downloading",len(imglist),"files...")

    if not os.path.exists(out):
        os.mkdir(out)

    print([source_url+x for x in imglist])

    #for f in imglist[:]:
    #    wget.download(pdsroot+f,datadir)
    results = ThreadPool(8).imap_unordered(download_url, [source_url+x for x in imglist])
    for r in results:
        print(r)

if __name__ == '__main__':
    download_img()

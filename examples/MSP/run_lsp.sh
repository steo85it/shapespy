module load py/python
source /adapt/nobackup/people/sberton2/RING/ring_env/bin/activate

cwd="/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS"

last=130 # 156
tiles=$(printf "%d " $(seq 61 ${last}) | xargs)
echo "Processing tiles ${tiles[@]}..."

#python get_lnac_in_box.py ${tiles[@]}
#python launch_sfs.py ${tiles[@]}

for t in $(seq 61 ${last}); do cd ${cwd}/220615/proc/tile_${t}; sbatch sfs_steps.sh; cd ${cwd}; done

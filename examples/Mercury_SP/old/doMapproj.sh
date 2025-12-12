
#!/bin/bash                                                                                                           
#SBATCH --account=j1010                                                                                               
#SBATCH --job-name=mappr                                                                                             
#SBATCH --nodes=1                                                                                                     
##SBATCH --ntasks-per-node=1                                                                                          
#SBATCH --cpus-per-task=8                                                                                             
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #                                                                                                       
#SBATCH --share                                                                                                       
##SBATCH --mem=30GB 

#export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
module load asp
module load isis/6.0.0

refdem=${1}
prjdir=${2}
adjust=${3}

imglist=( ?.cub ) #  ( n.cub o.cub q.cub Z.cub M.cub N.cub O.cub P.cub R.cub S.cub X.cub Y.cub r.cub t.cub v.cub x.cub z.cub )

for file in ${imglist[@]};
do                                                                                                                
    i=`echo ${file} | cut -f1 -d "."`
    MPP=`awk '{printf"%-7.3f",$2}'  ${i}.mpp`
    echo $i $MPP

#    if ! [ -z "$3" ]; then
    if (( $# == 2 )); then
	mapproject --mpp ${MPP} ${refdem} ${i}.cub ${prjdir}${i}.prj.tif --threads 10
    else
	mapproject --mpp ${MPP} ${refdem} ${i}.cub ${prjdir}${i}.prj.tif --threads 10 --bundle-adjust-prefix ${adjust}
    fi
done 
exit
cd prj_full                                                                                                           
stereo_gui ${prjlist[@]}                                                                                              
cd ..

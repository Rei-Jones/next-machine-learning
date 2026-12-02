#!/bin/bash
echo "Starting Job"

JOBID=$1

JOBNAME=$2

EVENT_TYPE=$3

PRESSURE=$4

CLUSTER=$5

echo "The JOBID number is: ${JOBID}"

echo "The JOBNAME number is: ${JOBNAME}"

echo "The event type is: ${EVENT_TYPE}"

echo "The Pressure is: ${PRESSURE}"

start=$(date +%s)

# setup nexus
echo "Setting up nexus"
source /software/nexus/setup_nexus.sh

# config
CONFIG=custom.config.mac
INIT=custom.init.mac

SEED=$(( (CLUSTER % 1000) * 1000 + JOBID ))
echo "The seed is: ${SEED}"



#edit config

sed -i "s#.*random_seed.*#/nexus/random_seed ${SEED}#" ${CONFIG}

if [ "$PRESSURE" == "1" ]; then
    N_EVENTS=122
    sed -i "s#.*gas_pressure.*#/Geometry/ATPC/gas_pressure 1. bar#" ${CONFIG}
    sed -i "s#.*cube_size.*#/Geometry/ATPC/cube_size 6.182 m#" ${CONFIG}

elif [ "$PRESSURE" == "5" ]; then
    N_EVENTS=88
    sed -i "s#.*gas_pressure.*#/Geometry/ATPC/gas_pressure 5. bar#" ${CONFIG}
    sed -i "s#.*cube_size.*#/Geometry/ATPC/cube_size 3.615 m#" ${CONFIG}

elif [ "$PRESSURE" == "10" ]; then
    N_EVENTS=81
    sed -i "s#.*gas_pressure.*#/Geometry/ATPC/gas_pressure 10. bar#" ${CONFIG}
    sed -i "s#.*cube_size.*#/Geometry/ATPC/cube_size 2.870 m#" ${CONFIG}

else
    echo "Unsupported pressure: ${PRESSURE}"
    exit 1
fi

echo "N_EVENTS: ${N_EVENTS}"
EID=$((N_EVENTS*JOBID + N_EVENTS))
sed -i "s#.*start_id.*#/nexus/persistency/start_id ${EID}#" ${CONFIG}

cat ${INIT}
cat ${CONFIG}

# run nexus

echo "running nexus"
nexus -n ${N_EVENTS} ${INIT}

# compress file

python3 CompressEvents.py ${EVENT_TYPE}

mv ${EVENT_TYPE}.h5 ${EVENT_TYPE}_nexus_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5

python3 SmearEvents.py ${EVENT_TYPE}_nexus_${PRESSURE}bar_${JOBID}_${CLUSTER}   1  5 ${PRESSURE} ${JOBID}
python3 SmearEvents.py ${EVENT_TYPE}_nexus_${PRESSURE}bar_${JOBID}_${CLUSTER} 1 0.1 ${PRESSURE} ${JOBID}

python3 ProjectPlots_nodiff.py --input_file ${EVENT_TYPE}_nexus_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5 --pressure "$PRESSURE" --type "${EVENT_TYPE}"
python3 ProjectPlots.py --input_file ${EVENT_TYPE}_5.0percent_smear_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5 --pressure "$PRESSURE" --diffusion "5.0percent"  --type "${EVENT_TYPE}"
python3 ProjectPlots.py --input_file ${EVENT_TYPE}_0.1percent_smear_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5 --pressure "$PRESSURE" --diffusion "0.1percent"  --type "${EVENT_TYPE}"

python3 get_event_data.py ${EVENT_TYPE}_nexus_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5 "events_full_range" $PRESSURE "nodiff" ${EVENT_TYPE}_${PRESSURE}_nodiff_limits.jsonl 2
python3 get_event_data.py ${EVENT_TYPE}_5.0percent_smear_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5 "events_full_range" $PRESSURE "5.0percent" ${EVENT_TYPE}_${PRESSURE}_5.0percent_limits.jsonl 2
python3 get_event_data.py ${EVENT_TYPE}_0.1percent_smear_${PRESSURE}bar_${JOBID}_${CLUSTER}.h5 "events_full_range" $PRESSURE "0.1percent" ${EVENT_TYPE}_${PRESSURE}_0.1percent_limits.jsonl 2

ls -ltrh

echo "Taring the h5 files"
tar -czf nudobe.tar *.h5 *.txt *.png *.jsonl

#cleanup
rm *.h5
rm *.mac
rm *.txt
rm *.py
rm *.jsonl
rm *.png

ls -ltrh

echo "FINISHED....EXITING"

end=$(date +%s)
let deltatime=end-start
let hours=deltatime/3600
let minutes=(deltatime/60)%60
let seconds=deltatime%60
printf "Time spent: %d:%02d:%02d\n" $hours $minutes $seconds

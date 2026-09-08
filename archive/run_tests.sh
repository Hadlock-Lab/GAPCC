#!/bin/bash



for i in $(seq .2 .1 .9);
do
	echo " "
	echo $i
	echo " "
	echo " "
	python test.py --test True -a $i -nr 100 --n_cpus 8
done

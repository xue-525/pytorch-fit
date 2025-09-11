#strace -e trace=open,openat,close python test.py 2>&1 &>log 
strace -e trace=open,openat,close python test_pt.py 2>&1 &>log 

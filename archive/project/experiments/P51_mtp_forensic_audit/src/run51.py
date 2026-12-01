"""All stored-data auditing runs strictly with CUDA hidden."""
import os
import socket

from clock51 import work
from common51 import provenance
from outcomes51 import audit_cells

if __name__=="__main__":
    assert socket.gethostname()=="compute-2"
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    clocks=work()
    audit_cells(clocks)
    provenance("reassessment")
    print("P51 endpoint, clock and paired checks complete",flush=True)

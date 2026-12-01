from preflight63 import presence


def r(identity,status):
    return {'representative':identity,'novel':status,'id':identity}


def test_equal_pools():
    a=[r('a',True),r('a',True),r('b',False),r(None,None)]
    assert presence(a,[0,1,2,3],[4,2,1,1])-presence(a,[0,1,2,3],[4,2,1,1])==0


def test_duplicate_and_known_delta():
    a=[r('a',True),r('a',True),r('a',True),r(None,None)]
    b=[r('b',True),r('c',True),r('d',True),r(None,None)]
    p=[0,0,1,1]
    assert presence(a,p,[8,4])==1
    assert presence(b,p,[8,4])==3
    assert presence(b[::-1],p[::-1],[8,4])==3
    assert len(b)==4

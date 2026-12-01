# imports karen module
from kanren import run, eq, membero, var, conde, lall, Relation, facts

# declares a parent relation and a logical variable to run the query
parent = Relation()
x = var()
z = var()

# stores family facts
facts(parent, ("tom", "claudia")) 
facts(parent, ("claudia", "grace"))
facts(parent, ("abe", "homer"))
facts(parent, ("homer", "bart"))

# rule that x is a grandparent of z if x is a parent of p and that p is a parent of z
def grandparent(x, z):
    p = var();
    return lall(parent(x, p), parent(p, z))

# query asks "give me the value of x given that grace is the grandchild"
print(run(1, x, grandparent(x, "grace")))

# second query: who is abe's grandchild?
print(run(1, z, grandparent("abe", z)))
import math

from scipy import stats as sps


L0 = 1.5
L1 = 4
N = 10 ** 4


# Uppgift 1
# p(k) = P(X>=k)
def p_value(k, l=L0) -> float:
    """Return the p-value for the measurement X=k (i.e. P(X>=k))."""
    return 1 - sum(math.exp(-l) * (l ** i) / math.factorial(i) for i in range(k))


# Uppgift 2
def uppgift_2():
    print("\nUppgift 2")
    for k in range(1, 4):
        print(f"p-värdet för {k} händelse(r) är p={p_value(k):.4f}.")


uppgift_2()


# Uppgift 3
def amount_bigger_than(numbers, k):
    """Return the amount of numbers in numbers that are >= k."""
    return len([n for n in numbers if n >= k])


def uppgift_3():
    print("\nUppgift 3")
    print(f"Vi genererar {N} slumptal från Po({L0}).")
    simulation = sps.poisson.rvs(mu=L0, size=N, random_state=67)
    for k in range(1, 4):
        higher = amount_bigger_than(simulation, k)
        print(f"{higher}/{N} tal är större än eller lika med {k} (motsvarar p={higher/N:.4f}).")
    print("Resultatet stämmer ganska bra överens med uppgift 2.")


uppgift_3()


# Uppgift 4
def find_critical_value(significance_level=0.05, l=L0):
    """Find the critical value and actual significance level for Po(λ=l) for λ>l."""
    k = 0
    while True:
        p = p_value(k, l)
        if p <= significance_level:
            return k, p
        k += 1


# Π(λ=l) = P(X>=c | λ=l)
def power(c, l=L1):
    """Find the power of a test which rejects H_0 if X>=c, given that λ=l in actuality."""
    return p_value(c, l)


def uppgift_4():
    print("\nUppgift 4")
    c, a = find_critical_value()
    print(f"Det kritiska området är x>={c}, vilket motsvarar en signifikansnivå α={a:.4f}.")
    print(f"Testet har då styrka Π={power(c):.4f}.")


uppgift_4()


# Uppgift 5
def uppgift_5():
    print("\nUppgift 5")
    c, a = find_critical_value()
    simulation = sps.poisson.rvs(mu=L1, size=N, random_state=76)
    styrka = amount_bigger_than(simulation, c)/N
    print(f"Med en simulation av {N} tal från Po({L1}) fås Π={styrka:.4f}.")
    print("Resultatet stämmer ganska bra överens med uppgift 4.")


uppgift_5()

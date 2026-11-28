"""Projet 2 — Massyl Sadoudi num étudiant: 289373 . Problème de Dirichlet -u'' = 1 sur ]-1, 1[, u(-1) = u(1) = 0.

Partie 1, déterministe : solution exacte et schéma des différences finies.
Partie 2, probabiliste : u(x) = E_x[tau] / 2, où tau est le temps de sortie du
mouvement brownien standard ; observation sur grille et correction par pont brownien.

Afin d'excuter le code, je vous invite mr à taper: python simulation_dirichlet.py            (les deux parties)
            python simulation_dirichlet.py --partie 1 (différences finies seules)
Dépendances : NumPy (1.17 ou plus) et Matplotlib (3.3 ou plus). Les tableaux CSV et les
figures PDF sont écrits dans le dossier « resultats » placé à côté de ce fichier, quel que
soit le dossier courant (modifiable avec --dossier).
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


DOSSIER_PAR_DEFAUT = Path(__file__).resolve().parent / "resultats"
# Partie 1 : nombres M de nœuds intérieurs, pas dx = 2/(M+1). M est impair : 0 est un nœud.
NOEUDS_ETUDIES = tuple(10 * 2**k - 1 for k in range(9))
NOEUDS_PROFIL = (9, 19, 39)
NOEUDS_SOLUTIONS = (3, 9)
# Partie 2 : pas de temps étudiés au centre, puis pas et départs du profil.
PAS_ETUDIES = (0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
PAS_PROFIL = 0.01
PAS_LOI = 0.05
DEPARTS_PROFIL = (-0.90, -0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75, 0.90)
# Dépassement moyen limite d'une marche gaussienne de variance 1 : -zeta(1/2) / sqrt(2 pi).
BETA = 1.4603545088095868 / np.sqrt(2 * np.pi)

ENCRE = "#191919"
GRIS = "#7A7A7A"
GRIS_AXES = "#666666"
COULEUR_GRILLE = "#F47230"
COULEUR_PONT = "#257DE0"
STYLE_FIGURES = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": ENCRE, "axes.labelcolor": ENCRE, "pdf.fonttype": 42,
}


def verifier(condition, message):
    """Arrête le programme si un contrôle échoue (indépendant de l'option -O de Python)."""
    if not condition:
        raise RuntimeError("Contrôle échoué : " + message)


# ---------------------------------------------------------------------------------------------
# Partie 1 — approche déterministe
# ---------------------------------------------------------------------------------------------

def solution_exacte(x):
    """Solution de -u'' = 1 avec u(-1) = u(1) = 0."""
    return (1.0 - np.asarray(x) ** 2) / 2.0


def second_probleme_exact(x):
    """Solution de -w'' = 8u avec w(-1) = w(1) = 0 ; la partie 2 l'identifie à E_x[tau^2]."""
    x = np.asarray(x)
    return 5.0 / 3.0 - 2.0 * x**2 + x**4 / 3.0


def second_membre_w(x):
    """Second membre 8u(x) = 4(1 - x^2) du second problème modèle."""
    return 8.0 * solution_exacte(x)


def resoudre_differences_finies(second_membre, interieurs):
    """Schéma centré à trois points pour -v'' = f sur ]-1, 1[, avec v(-1) = v(1) = 0.

    Les nœuds sont x_i = -1 + i dx, dx = 2/(M+1), où M = interieurs. Le système
    (2 V_i - V_{i-1} - V_{i+1}) / dx^2 = f(x_i) est résolu par l'algorithme de Thomas :
    les pivots valent d_1 = 2 et d_i = 2 - 1/d_{i-1} = (i+1)/i >= 1, sans permutation.
    Renvoie les M + 2 nœuds et la solution discrète, valeurs au bord comprises.
    """
    if interieurs < 1:
        raise ValueError("Il faut au moins un nœud intérieur.")
    noeuds = np.linspace(-1.0, 1.0, interieurs + 2)
    pas = 2.0 / (interieurs + 1)
    seconds = pas**2 * np.asarray(second_membre(noeuds[1:-1]), dtype=float)
    pivots = np.empty(interieurs)
    reduits = np.empty(interieurs)
    pivots[0], reduits[0] = 2.0, seconds[0]
    for i in range(1, interieurs):          # descente
        pivots[i] = 2.0 - 1.0 / pivots[i - 1]
        reduits[i] = seconds[i] + reduits[i - 1] / pivots[i - 1]
    valeurs = np.zeros(interieurs + 2)
    valeurs[interieurs] = reduits[-1] / pivots[-1]
    for i in range(interieurs - 2, -1, -1):  # remontée
        valeurs[i + 1] = (reduits[i] + valeurs[i + 2]) / pivots[i]
    return noeuds, valeurs


def controler_partie_1():
    """Corollaire 2.6 sur un petit maillage : schéma exact pour u, erreur connue pour w."""
    noeuds, u_discret = resoudre_differences_finies(np.ones_like, 9)
    verifier(np.allclose(u_discret, solution_exacte(noeuds), rtol=0, atol=1e-12),
             "le schéma doit être exact aux nœuds pour -u'' = 1.")
    _, w_discret = resoudre_differences_finies(second_membre_w, 9)
    verifier(np.allclose(w_discret - second_probleme_exact(noeuds),
                         0.2**2 / 3 * (1 - noeuds**2), rtol=0, atol=1e-12),
             "l'erreur commise sur w doit valoir dx^2 (1 - x^2) / 3.")


def etudier_differences_finies():
    """Erreurs nodales maximales des deux problèmes modèles, maillage par maillage."""
    lignes = []
    for interieurs in NOEUDS_ETUDIES:
        pas = 2.0 / (interieurs + 1)
        noeuds, u_discret = resoudre_differences_finies(np.ones_like, interieurs)
        _, w_discret = resoudre_differences_finies(second_membre_w, interieurs)
        ecarts_w = w_discret - second_probleme_exact(noeuds)
        lignes.append(dict(
            interieurs=interieurs, pas_espace=pas,
            erreur_u=float(np.max(np.abs(u_discret - solution_exacte(noeuds)))),
            erreur_w=float(np.max(np.abs(ecarts_w))), erreur_w_predite=pas**2 / 3,
            ecart_a_la_formule=float(np.max(np.abs(ecarts_w - pas**2 / 3 * (1 - noeuds**2)))),
            ordre_w=None))
    for precedente, ligne in zip(lignes, lignes[1:]):
        ligne["ordre_w"] = float(np.log2(precedente["erreur_w"] / ligne["erreur_w"]))
    return lignes


# ---------------------------------------------------------------------------------------------
# Partie 2 — approche probabiliste : Monte Carlo et pont brownien
# ---------------------------------------------------------------------------------------------

def probabilite_sortie_pont(depart, arrivee, pas):
    """Probabilité de toucher au moins un bord, pour deux extrémités intérieures.

    La série des images est évaluée en coordonnées réduites dans ]0, 1[.
    La majoration du reste est uniforme par rapport aux deux extrémités.
    """
    if not np.isfinite(pas) or pas <= 0:
        raise ValueError("Le pas doit être strictement positif et fini.")
    depart, arrivee = np.asarray(depart), np.asarray(arrivee)
    if not (np.all(np.abs(depart) < 1) and np.all(np.abs(arrivee) < 1)):
        raise ValueError("Le pont de cette formule a ses deux extrémités dans ]-1, 1[.")
    bas_depart, bas_arrivee = (1 + depart) / 2, (1 + arrivee) / 2
    haut_depart, haut_arrivee = (1 - depart) / 2, (1 - arrivee) / 2
    duree_reduite = pas / 4.0
    facteur = 2.0 / duree_reduite
    ecart = (arrivee - depart) / 2
    probabilite = (np.exp(-facteur * bas_depart * bas_arrivee)
                   + np.exp(-facteur * haut_depart * haut_arrivee))
    rang = 1
    while True:
        image_basse = np.exp(-facteur * (rang + bas_depart) * (rang + bas_arrivee))
        image_haute = np.exp(-facteur * (rang + haut_depart) * (rang + haut_arrivee))
        image_directe = np.exp(-facteur * rang * (rang + ecart))
        image_inverse = np.exp(-facteur * rang * (rang - ecart))
        probabilite += image_basse + image_haute - image_directe - image_inverse

        premier_terme = 4 * np.exp(-facteur * rang * (rang + 1))
        denominateur = -np.expm1(-2 * facteur * (rang + 1))
        if premier_terme <= 1e-14 * denominateur:
            break
        rang += 1
    return np.clip(probabilite, 0.0, 1.0)


def probabilites_un_bord(departs, arrivees, pas):
    """Probabilités p_- et p_+ de toucher le bord -1, puis le bord +1 (principe de réflexion)."""
    proba_bas = np.exp((-2.0 / pas) * (1 + departs) * (1 + arrivees))
    proba_haut = np.exp((-2.0 / pas) * (1 - departs) * (1 - arrivees))
    return proba_bas, proba_haut


def tirer_franchissements(departs, arrivees, pas, generateur):
    """Test des deux bords avec un seul uniforme par pont."""
    proba_bas, proba_haut = probabilites_un_bord(departs, arrivees, pas)
    uniformes = generateur.random(departs.size)

    # Pour une union, max(p_bas, p_haut) <= p_union <= p_bas + p_haut.
    sorties = uniformes < np.maximum(proba_bas, proba_haut)
    a_preciser = (~sorties) & (uniformes < proba_bas + proba_haut)
    if np.any(a_preciser):
        seuils = probabilite_sortie_pont(departs[a_preciser], arrivees[a_preciser], pas)
        sorties[a_preciser] = uniformes[a_preciser] < seuils
    return sorties


def simuler_temps_sortie(depart, pas, nombre, generateur):
    """Simule les deux méthodes sur les mêmes trajectoires.

    Renvoie, trajectoire par trajectoire, la date de sortie observée sur la grille, la date
    de sortie détectée par pont et le dépassement |X| - 1 à la première observation
    extérieure.
    """
    if not -1 <= depart <= 1 or not np.isfinite(pas) or pas <= 0 or nombre < 1:
        raise ValueError("Le départ doit être dans [-1, 1], le pas et l’effectif positifs.")
    if abs(depart) == 1:
        return np.zeros(nombre), np.zeros(nombre), np.zeros(nombre)

    indices = np.arange(nombre)
    positions = np.full(nombre, depart, dtype=float)
    etapes_grille = np.zeros(nombre, dtype=np.int64)
    etapes_pont = np.zeros(nombre, dtype=np.int64)
    depassements = np.zeros(nombre)
    racine_pas = np.sqrt(pas)
    etape = 0

    while indices.size:
        etape += 1
        arrivees = positions + racine_pas * generateur.standard_normal(indices.size)
        dehors = np.abs(arrivees) >= 1.0
        pont_en_cours = etapes_pont[indices] == 0

        etapes_grille[indices[dehors]] = etape
        depassements[indices[dehors]] = np.abs(arrivees[dehors]) - 1.0
        etapes_pont[indices[dehors & pont_en_cours]] = etape

        a_tester = (~dehors) & pont_en_cours
        if np.any(a_tester):
            sorties = tirer_franchissements(positions[a_tester], arrivees[a_tester],
                                            pas, generateur)
            etapes_pont[indices[a_tester][sorties]] = etape

        # Après une sortie cachée, la même trajectoire continue pour la méthode sur grille.
        indices = indices[~dehors]
        positions = arrivees[~dehors]

    return pas * etapes_grille, pas * etapes_pont, depassements


def reference_pont(depart, pas):
    """Espérance de h ceil(tau/h) / 2, calculée par la série spectrale de survie."""
    if not -1 <= depart <= 1 or not np.isfinite(pas) or pas <= 0:
        raise ValueError("Le départ doit être dans [-1, 1] et le pas strictement positif.")
    if abs(depart) == 1:
        return 0.0
    # Au-delà de lambda_n * pas = 45, les facteurs exponentiels sont négligeables.
    dernier_indice = max(1, int(np.ceil(np.sqrt(8 * 45 / pas) / np.pi)))
    impairs = np.arange(1, dernier_indice + 1, 2)
    exposants = (np.pi * impairs) ** 2 * pas / 8
    coefficients = np.sin(impairs * np.pi * (depart + 1) / 2) / impairs
    decroissances = np.exp(-exposants)
    serie = np.sum(coefficients * decroissances / (-np.expm1(-exposants)))
    return (pas / 2) * (1 + 4 * serie / np.pi)


def survie_exacte(depart, instants):
    """Fonction de survie S_x(t) = P_x(tau > t), par la série en sinus du brownien tué."""
    instants = np.atleast_1d(np.asarray(instants, dtype=float))
    survie = np.ones_like(instants)
    positifs = instants > 0
    if np.any(positifs) and abs(depart) < 1:
        dernier_indice = max(1, int(np.ceil(np.sqrt(8 * 45 / instants[positifs].min()) / np.pi)))
        impairs = np.arange(1, dernier_indice + 1, 2)
        valeurs_propres = (np.pi * impairs) ** 2 / 8
        coefficients = 4 / np.pi * np.sin(impairs * np.pi * (depart + 1) / 2) / impairs
        survie[positifs] = np.exp(-np.outer(instants[positifs], valeurs_propres)) @ coefficients
    elif np.any(positifs):
        survie[positifs] = 0.0
    return np.clip(survie, 0.0, 1.0)


def controler_partie_2():
    """Exemple des extrémités opposées, encadrement de la réunion et biais h/4 du pont."""
    verifier(abs(float(probabilite_sortie_pont(-0.9, 0.9, 0.2)) - 0.2808216) < 1e-6,
             "probabilité de franchissement pour a = -0,9, b = 0,9 et h = 0,2.")
    departs, arrivees = np.random.default_rng(0).uniform(-0.999, 0.999, size=(2, 1000))
    for pas in (0.01, 0.2, 1.0):
        proba = probabilite_sortie_pont(departs, arrivees, pas)
        proba_bas, proba_haut = probabilites_un_bord(departs, arrivees, pas)
        verifier(np.all(proba >= np.maximum(proba_bas, proba_haut) - 1e-12)
                 and np.all(proba <= proba_bas + proba_haut + 1e-12),
                 "encadrement max(p-, p+) <= p <= p- + p+.")
    verifier(abs(reference_pont(0.0, 0.01) - 0.5 - 0.01 / 4) < 1e-9,
             "le biais du pont doit valoir h/4 au centre.")
    instants = 0.05 * np.arange(1001)
    verifier(abs(0.025 * np.sum(survie_exacte(0.0, instants)) - reference_pont(0.0, 0.05)) < 1e-9,
             "la somme des survies doit redonner l'espérance exacte de l'estimateur par pont.")


def decrire_echantillon(valeurs):
    """Moyenne et demi-largeur de l'intervalle de confiance asymptotique à 95 %."""
    moyenne = np.mean(valeurs)
    demi_largeur = 1.96 * np.std(valeurs, ddof=1) / np.sqrt(valeurs.size)
    return float(moyenne), float(demi_largeur)


def comparer_methodes(depart, pas, nombre, graine):
    """Estimations de u(x) par les deux méthodes, sur les mêmes trajectoires.

    Renvoie une ligne de tableau et les deux échantillons de dates de sortie.
    """
    if nombre < 2:
        raise ValueError("Deux trajectoires au moins sont nécessaires pour estimer la variance.")
    generateur = np.random.default_rng(graine)
    temps_grille, temps_pont, depassements = simuler_temps_sortie(depart, pas, nombre,
                                                                  generateur)
    exacte = float(solution_exacte(depart))
    moyenne_grille, marge_grille = decrire_echantillon(temps_grille / 2)
    moyenne_pont, marge_pont = decrire_echantillon(temps_pont / 2)
    gain, marge_gain = decrire_echantillon((temps_grille - temps_pont) / 2)
    depassement, marge_depassement = decrire_echantillon(depassements)
    terme, marge_terme = decrire_echantillon(depassements + depassements**2 / 2)
    ligne = dict(depart=depart, pas=pas, trajectoires=nombre, solution_exacte=exacte,
                 moyenne_grille=moyenne_grille, marge_grille=marge_grille,
                 moyenne_pont=moyenne_pont, marge_pont=marge_pont,
                 erreur_relative_grille=abs(moyenne_grille - exacte) / exacte if exacte else None,
                 erreur_relative_pont=abs(moyenne_pont - exacte) / exacte if exacte else None,
                 gain_apparie=gain, marge_gain=marge_gain,
                 reference_pont=reference_pont(depart, pas),
                 depassement_moyen=depassement, marge_depassement=marge_depassement,
                 terme_depassement=terme, marge_terme_depassement=marge_terme)
    return ligne, temps_grille, temps_pont


# ---------------------------------------------------------------------------------------------
# Tableaux et figures
# ---------------------------------------------------------------------------------------------

def enregistrer_tableau(chemin, lignes):
    """Écrit une liste de dictionnaires dans un fichier CSV."""
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        redacteur = csv.DictWriter(fichier, fieldnames=lignes[0].keys())
        redacteur.writeheader()
        redacteur.writerows(lignes)


def colonne(lignes, nom):
    return np.array([ligne[nom] for ligne in lignes], dtype=float)


def graduation_francaise(valeur, _position=None):
    """Graduation avec virgule décimale et vrai signe moins."""
    return f"{valeur:g}".replace(".", ",").replace("-", "−")


def legende(axes, **options):
    """Légende sans cadre visible, sur fond blanc pour masquer le quadrillage."""
    axes.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95,
                **options)


def nombre_mathtext(valeur):
    """Nombre décimal à virgule pour une légende en mode mathématique."""
    return f"{valeur:g}".replace(".", "{,}")


def nouvelle_figure(colonnes=1, hauteur=2.55, largeur=6.1):
    """Figure à mise en page contrainte ; repli pour Matplotlib antérieur à 3.6."""
    try:
        return plt.subplots(1, colonnes, figsize=(largeur, hauteur), layout="constrained")
    except TypeError:
        return plt.subplots(1, colonnes, figsize=(largeur, hauteur), constrained_layout=True)


def preparer_axes(axes, graduations_francaises=True):
    """Style commun : axes discrets, quadrillage horizontal léger, graduations françaises."""
    for cote in ("top", "right"):
        axes.spines[cote].set_visible(False)
    for cote in ("bottom", "left"):
        axes.spines[cote].set_color(GRIS_AXES)
    axes.tick_params(color=GRIS_AXES, labelcolor=ENCRE)
    axes.grid(axis="y", color="#E4E4E4", lw=0.6)
    axes.set_axisbelow(True)
    if graduations_francaises:
        axes.xaxis.set_major_formatter(FuncFormatter(graduation_francaise))
        axes.yaxis.set_major_formatter(FuncFormatter(graduation_francaise))


def tracer_solutions_differences_finies(dossier):
    """Partie 1 : solutions discrètes sur deux maillages grossiers, et solutions exactes."""
    figure, panneaux = nouvelle_figure(2, 2.5)
    abscisses = np.linspace(-1, 1, 300)
    styles = (dict(marker="s", ms=4.8, color=GRIS),
              dict(marker="o", ms=4.2, mfc="white", mec=ENCRE, mew=0.9))
    for axes, second_membre, exacte, titre, plafond in zip(
        panneaux, (np.ones_like, second_membre_w), (solution_exacte, second_probleme_exact),
        (r"Problème $-u'' = 1$", r"Problème $-w'' = 8u$"), (0.6, 1.95)
    ):
        preparer_axes(axes)
        axes.plot(abscisses, exacte(abscisses), color=ENCRE, lw=1.2, label="Solution exacte")
        for interieurs, style in zip(NOEUDS_SOLUTIONS, styles):
            noeuds, valeurs = resoudre_differences_finies(second_membre, interieurs)
            axes.plot(noeuds, valeurs, ls="none", **style,
                      label=r"$\Delta x = " + nombre_mathtext(2 / (interieurs + 1)) + "$")
        axes.set(title=titre, xlabel=r"$x$", ylim=(0, plafond), xticks=[-1, -0.5, 0, 0.5, 1])
    panneaux[0].set_ylabel("Valeur aux nœuds")
    legende(panneaux[0], loc="lower center")
    figure.savefig(dossier / "solutions_differences_finies.pdf")
    plt.close(figure)


def tracer_differences_finies(dossier, lignes):
    """Partie 1 : erreur nodale du second problème et erreurs maximales selon le pas."""
    figure, (gauche, droite) = nouvelle_figure(2, 2.55)
    preparer_axes(gauche)
    abscisses = np.linspace(-1, 1, 300)
    gauche.plot(abscisses, (1 - abscisses**2) / 3, color=ENCRE, lw=1.1,
                label=r"$(1-x^2)/3$")
    for interieurs, repere, taille in zip(NOEUDS_PROFIL, ("o", "s", "^"), (4.4, 3.6, 3.2)):
        pas = 2.0 / (interieurs + 1)
        noeuds, w_discret = resoudre_differences_finies(second_membre_w, interieurs)
        gauche.plot(noeuds, (w_discret - second_probleme_exact(noeuds)) / pas**2, repere,
                    ms=taille, mfc="white", mec=ENCRE, mew=0.8,
                    label=r"$\Delta x = " + nombre_mathtext(pas) + "$")
    gauche.set(xlabel=r"Nœud $x_i$", ylabel=r"$(W_i - w(x_i))\,/\,\Delta x^2$",
               xlim=(-1.05, 1.05), ylim=(-0.01, 0.42), xticks=[-1, -0.5, 0, 0.5, 1])
    legende(gauche, loc="lower center", ncol=2, fontsize=7.3)

    droite.set_xscale("log")
    droite.set_yscale("log")
    preparer_axes(droite, graduations_francaises=False)
    pas = colonne(lignes, "pas_espace")
    droite.plot(pas, pas**2 / 3, color=ENCRE, lw=1.0, ls="--", label=r"$\Delta x^2/3$")
    droite.plot(pas, colonne(lignes, "erreur_w"), "o", ms=4.2, mfc="white", mec=ENCRE,
                mew=0.9, label=r"Problème en $w$")
    erreurs_u = colonne(lignes, "erreur_u")
    visibles = erreurs_u > 0
    droite.plot(pas[visibles], erreurs_u[visibles], "s", ms=3.6, color=GRIS,
                label=r"Problème en $u$ (arrondis)")
    droite.set(xlabel=r"Pas d'espace $\Delta x$", ylabel="Erreur nodale maximale")
    legende(droite, loc="center right", fontsize=7.3)
    figure.savefig(dossier / "differences_finies.pdf")
    plt.close(figure)


def tracer_trajectoires(dossier, graine, nombre=5, pas=5e-4):
    """Trajectoires browniennes issues de 0, simulées finement jusqu'à leur sortie."""
    generateur = np.random.default_rng(graine)
    figure, axes = nouvelle_figure(1, 2.5)
    preparer_axes(axes)
    for borne in (-1, 1):
        axes.axhline(borne, ls="--", lw=0.9, color=ENCRE)
    axes.axvline(1.0, ls=":", lw=1.0, color=GRIS)
    durees = []
    for _ in range(nombre):
        chemin = np.zeros(1)
        while True:
            suite = chemin[-1] + np.cumsum(np.sqrt(pas) * generateur.standard_normal(4096))
            dehors = np.flatnonzero(np.abs(suite) >= 1)
            if dehors.size:
                chemin = np.r_[chemin, suite[:dehors[0] + 1]]
                break
            chemin = np.r_[chemin, suite]
        instants = pas * np.arange(chemin.size)
        durees.append(instants[-1])
        axes.plot(instants, chemin, lw=0.6, color=COULEUR_PONT, alpha=0.9)
        axes.plot(instants[-1], np.sign(chemin[-1]), "o", ms=4.2, color=ENCRE, zorder=4)
    axes.plot([], [], lw=0.8, color=COULEUR_PONT, label="Trajectoires issues de $x = 0$")
    axes.plot([], [], "o", ms=4.2, color=ENCRE, label=r"Sortie, à l'instant $\tau$")
    axes.plot([], [], ls=":", lw=1.0, color=GRIS, label=r"$\mathbb{E}_0[\tau] = 1$")
    axes.set(xlabel=r"Temps $t$", ylabel=r"$X_t$", ylim=(-1.25, 1.25),
             xlim=(0, max(durees) * 1.03), yticks=[-1, -0.5, 0, 0.5, 1])
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False)
    figure.savefig(dossier / "trajectoires_browniennes.pdf")
    plt.close(figure)
    return durees


def tracer_excursion(dossier):
    """Pont conditionnel illustratif, choisi pour rendre le franchissement visible."""
    duree, nombre = 0.2, 256
    temps = np.linspace(0, duree, nombre + 1)
    generateur = np.random.default_rng(22)
    increments = generateur.normal(0, np.sqrt(duree / nombre), nombre)
    brownien = np.r_[0.0, np.cumsum(increments)]
    corde = 0.78 + (0.75 - 0.78) * temps / duree
    pont = corde + brownien - temps * brownien[-1] / duree
    figure, axes = nouvelle_figure(1, 2.25)
    preparer_axes(axes)
    axes.axhline(1, ls="--", lw=1, color=ENCRE, label="Bord $+1$")
    axes.fill_between(temps, 1, pont, where=pont >= 1, interpolate=True,
                      color=COULEUR_GRILLE, alpha=0.35, lw=0)
    axes.plot(temps, pont, lw=1.0, color=COULEUR_PONT, label="Pont sur maillage fin")
    axes.scatter([0, duree], [0.78, 0.75], s=26, color=ENCRE, zorder=4,
                 label="Positions observées")
    axes.set(xlabel=r"Temps $s$", ylabel="Position", ylim=(0.57, 1.22),
             xticks=[0, 0.05, 0.10, 0.15, 0.20], yticks=[0.6, 0.8, 1, 1.2])
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False)
    figure.savefig(dossier / "excursion_pont.pdf")
    plt.close(figure)


def tracer_probabilite_franchissement(dossier, depart=-0.9, arrivee_exemple=0.9, pas_exemple=0.2):
    """Probabilité de franchissement du pont, encadrement de la réunion et formule erronée."""
    figure, (gauche, droite) = nouvelle_figure(2, 2.65)
    arrivees = np.linspace(-0.999, 0.999, 500)
    departs = np.full_like(arrivees, depart)
    proba_bas, proba_haut = probabilites_un_bord(departs, arrivees, pas_exemple)
    exacte = probabilite_sortie_pont(departs, arrivees, pas_exemple)
    # Erreur à éviter : distance de chaque extrémité à son propre bord le plus proche.
    erronee = np.exp(-2 * (1 - abs(depart)) * (1 - np.abs(arrivees)) / pas_exemple)
    preparer_axes(gauche)
    gauche.plot(arrivees, erronee, ls="-.", lw=0.9, color=GRIS, label="Bords les plus proches")
    gauche.plot(arrivees, proba_bas, ls="--", lw=1.0, color=ENCRE, label=r"$p_-$")
    gauche.plot(arrivees, proba_haut, ls=":", lw=1.2, color=ENCRE, label=r"$p_+$")
    gauche.plot(arrivees, proba_bas + proba_haut, lw=0.8, color=GRIS, label=r"$p_- + p_+$")
    gauche.plot(arrivees, exacte, lw=1.6, color=COULEUR_PONT, label=r"$p$ exacte")
    gauche.plot([arrivee_exemple],
                [float(probabilite_sortie_pont(depart, arrivee_exemple, pas_exemple))],
                "o", ms=4.2, color=COULEUR_PONT)
    gauche.set(xlabel=r"Arrivée $b$  ($a = " + nombre_mathtext(depart)
               + r"$, $h = " + nombre_mathtext(pas_exemple) + "$)",
               ylabel="Probabilité", xlim=(-1, 1), ylim=(0, 1.02),
               xticks=[-1, -0.5, 0, 0.5, 1], title="En fonction de l'arrivée")
    legende(gauche, loc="upper center", fontsize=7.2, ncol=2)

    pas = np.linspace(0.01, 1.0, 200)
    une_borne = np.exp(-2 * (1 + depart) * (1 + arrivee_exemple) / pas)
    exacte_pas = np.array([float(probabilite_sortie_pont(depart, arrivee_exemple, h))
                           for h in pas])
    preparer_axes(droite)
    droite.plot(pas, une_borne, ls="--", lw=1.0, color=ENCRE, label=r"$p_- = p_+$")
    droite.plot(pas, 2 * une_borne, lw=0.8, color=GRIS, label=r"$p_- + p_+$")
    droite.plot(pas, exacte_pas, lw=1.6, color=COULEUR_PONT, label=r"$p$ exacte")
    droite.axvline(pas_exemple, ls=":", lw=1.0, color=GRIS)
    droite.set(xlabel=r"Pas $h$  ($a = " + nombre_mathtext(depart) + r"$, $b = "
               + nombre_mathtext(arrivee_exemple) + "$)", xlim=(0, 1), ylim=(0, 1.02),
               title="En fonction du pas")
    legende(droite, loc="upper left", fontsize=7.2)
    figure.savefig(dossier / "probabilite_franchissement.pdf")
    plt.close(figure)


def tracer_biais(dossier, lignes):
    """Écarts signés à u(0) des deux méthodes, avec leurs références théoriques."""
    pas = colonne(lignes, "pas")
    reference = colonne(lignes, "solution_exacte")
    figure, panneaux = nouvelle_figure(2, 2.55)
    for axes, methode, couleur, titre in zip(
        panneaux, ("grille", "pont"), (COULEUR_GRILLE, COULEUR_PONT),
        ("Observation sur grille", "Correction par pont")
    ):
        axes.set_xscale("log")
        preparer_axes(axes)
        axes.errorbar(pas, colonne(lignes, "moyenne_" + methode) - reference,
                      yerr=colonne(lignes, "marge_" + methode), fmt="o", ms=3.6,
                      capsize=2.4, color=couleur, lw=1.0, label="Monte Carlo (IC à 95 %)")
        axes.axhline(0, lw=0.6, color=GRIS_AXES)
        axes.set(xlabel=r"Pas $h$ (échelle logarithmique)", title=titre,
                 xticks=[0.001, 0.01, 0.1])
    panneaux[0].set_ylabel(r"Écart à $u(0)$")
    pas_lisses = np.geomspace(pas.min(), pas.max(), 120)
    panneaux[0].plot(pas_lisses, BETA * np.sqrt(pas_lisses), ls="--", color=ENCRE, lw=1,
                     label=r"Équivalent $\beta\sqrt{h}$")
    biais_pont = np.array([reference_pont(0, pas_local) - 0.5 for pas_local in pas_lisses])
    panneaux[1].plot(pas_lisses, biais_pont, color=ENCRE, lw=1.1,
                     label="Biais exact (série spectrale)")
    for axes in panneaux:
        legende(axes, loc="upper left", fontsize=7.3)
    figure.savefig(dossier / "biais_discretisation.pdf")
    plt.close(figure)


def tracer_depassement(dossier, lignes):
    """Dépassement moyen normalisé, puis biais de la grille en échelle log-log."""
    pas = colonne(lignes, "pas")
    racines = np.sqrt(pas)
    figure, (gauche, droite) = nouvelle_figure(2, 2.6)
    gauche.set_xscale("log")
    preparer_axes(gauche)
    gauche.errorbar(pas, colonne(lignes, "depassement_moyen") / racines,
                    yerr=colonne(lignes, "marge_depassement") / racines, fmt="o", ms=3.6,
                    capsize=2.4, color=COULEUR_GRILLE, lw=1.0,
                    label=r"$\mathbb{E}_0[O_h]\,/\sqrt{h}$ (IC à 95 %)")
    gauche.axhline(BETA, ls="--", lw=1.0, color=ENCRE,
                   label=r"$\beta \simeq " + nombre_mathtext(round(BETA, 4)) + "$")
    gauche.set(xlabel=r"Pas $h$ (échelle logarithmique)", xticks=[0.001, 0.01, 0.1],
               ylabel="Dépassement normalisé", ylim=(0.55, 0.62),
               title="Dépassement moyen du bord")
    legende(gauche, loc="upper left", fontsize=7.3)

    droite.set_xscale("log")
    droite.set_yscale("log")
    preparer_axes(droite, graduations_francaises=False)
    droite.xaxis.set_major_formatter(FuncFormatter(graduation_francaise))
    droite.errorbar(pas, colonne(lignes, "moyenne_grille") - colonne(lignes, "solution_exacte"),
                    yerr=colonne(lignes, "marge_grille"), fmt="o", ms=4.0, capsize=2.2,
                    color=COULEUR_GRILLE, lw=1.0, label=r"$u^h_{\mathrm{g}}(0) - u(0)$")
    droite.errorbar(pas, colonne(lignes, "terme_depassement"),
                    yerr=colonne(lignes, "marge_terme_depassement"), fmt="s", ms=5.4,
                    mfc="none", mec=ENCRE, mew=0.8, ecolor=ENCRE, capsize=0, lw=0.8,
                    label=r"$\mathbb{E}_0[O_h] + \frac{1}{2}\,\mathbb{E}_0[O_h^2]$")
    pas_lisses = np.geomspace(pas.min(), pas.max(), 120)
    droite.plot(pas_lisses, BETA * np.sqrt(pas_lisses), ls="--", lw=1.0, color=ENCRE,
                label=r"$\beta\sqrt{h}$, pente $1/2$")
    droite.set(xlabel=r"Pas $h$ (échelle logarithmique)", xticks=[0.001, 0.01, 0.1],
               title="Biais de la grille (log-log)")
    legende(droite, loc="upper left", fontsize=7.3)
    figure.savefig(dossier / "depassement_grille.pdf")
    plt.close(figure)


def tracer_loi_sortie(dossier, temps_grille, temps_pont, pas):
    """Fonction de survie exacte de tau et lois empiriques des deux dates de sortie (x = 0)."""
    figure, (gauche, droite) = nouvelle_figure(2, 2.6)
    instants = np.linspace(0, 6, 601)
    exacte = survie_exacte(0.0, instants)
    for axes, logarithmique, limite in ((gauche, False, 3.0), (droite, True, 6.0)):
        if logarithmique:
            axes.set_yscale("log")
        preparer_axes(axes, graduations_francaises=not logarithmique)
        if logarithmique:
            axes.xaxis.set_major_formatter(FuncFormatter(graduation_francaise))
        rangs = np.arange(int(round(limite / pas)) + 1)
        for temps, couleur, libelle in (
            (temps_grille, COULEUR_GRILLE, r"$\mathbb{P}_0(T^h_{\mathrm{g}} > t)$"),
            (temps_pont, COULEUR_PONT, r"$\mathbb{P}_0(T^h_{\mathrm{p}} > t)$"),
        ):
            etapes = np.sort(np.rint(temps / pas).astype(np.int64))
            survie = 1 - np.searchsorted(etapes, rangs, side="right") / etapes.size
            visibles = survie > 0
            axes.step(pas * rangs[visibles], survie[visibles], where="post", lw=1.0,
                      color=couleur, label=libelle)
        dans_fenetre = instants <= limite
        axes.plot(instants[dans_fenetre], exacte[dans_fenetre], lw=1.1, color=ENCRE,
                  label=r"$S_0(t) = \mathbb{P}_0(\tau > t)$")
        axes.set(xlabel=r"$t$", xlim=(0, limite))
    gauche.set(ylim=(0, 1.03), title=r"Fonctions de survie, $h = "
               + nombre_mathtext(pas) + "$")
    droite.set(ylim=(1e-4, 1.5), title="Même figure, ordonnée logarithmique")
    legende(gauche, loc="upper right", fontsize=7.3)
    figure.savefig(dossier / "loi_temps_sortie.pdf")
    plt.close(figure)


def tracer_moyennes_cumulees(dossier, temps_grille, temps_pont, pas):
    """Moyennes empiriques des deux estimateurs selon le nombre de trajectoires (x = 0)."""
    figure, axes = nouvelle_figure(1, 2.6)
    axes.set_xscale("log")
    preparer_axes(axes, graduations_francaises=False)
    axes.yaxis.set_major_formatter(FuncFormatter(graduation_francaise))
    effectifs = np.arange(1, temps_pont.size + 1)
    selection = np.unique(np.geomspace(10, effectifs[-1], 500).astype(np.int64)) - 1
    reference = reference_pont(0.0, pas)
    demi_largeur = 1.96 / np.sqrt(6 * effectifs[selection])
    axes.fill_between(effectifs[selection], reference - demi_largeur, reference + demi_largeur,
                      color=COULEUR_PONT, alpha=0.15, lw=0,
                      label=r"$u^h_{\mathrm{p}}(0) \pm 1{,}96/\sqrt{6n}$")
    for temps, couleur, libelle in ((temps_grille, COULEUR_GRILLE, "Moyenne sur grille"),
                                    (temps_pont, COULEUR_PONT, "Moyenne par pont")):
        moyennes = np.cumsum(temps / 2) / effectifs
        axes.plot(effectifs[selection], moyennes[selection], lw=1.1, color=couleur,
                  label=libelle)
    axes.axhline(0.5, ls="--", lw=0.9, color=ENCRE, label=r"$u(0) = 1/2$")
    axes.set(xlabel=r"Nombre de trajectoires $n$ (échelle logarithmique)",
             ylabel="Moyenne empirique", xlim=(10, effectifs[-1]), ylim=(0.3, 0.75))
    legende(axes, loc="upper right", ncol=2, fontsize=7.3)
    figure.savefig(dossier / "moyennes_cumulees.pdf")
    plt.close(figure)


def tracer_profil(dossier, lignes):
    """Estimations de u(x) aux neuf points de départ, et solution exacte."""
    figure, axes = nouvelle_figure(1, 2.6)
    preparer_axes(axes)
    abscisses = np.linspace(-1, 1, 300)
    axes.plot(abscisses, solution_exacte(abscisses), color=ENCRE, lw=1.3,
              label="Solution exacte")
    for methode, libelle, repere, couleur in [
        ("grille", "Grille", "s", COULEUR_GRILLE), ("pont", "Pont", "o", COULEUR_PONT)
    ]:
        axes.errorbar(colonne(lignes, "depart"), colonne(lignes, "moyenne_" + methode),
                      yerr=colonne(lignes, "marge_" + methode), fmt=repere, ms=4,
                      capsize=2.3, color=couleur, label=libelle, lw=1)
    axes.set(xlabel=r"Point de départ $x$", ylabel=r"Estimation de $u(x)$",
             xlim=(-1.04, 1.04), ylim=(-0.015, 0.62), xticks=[-1, -0.5, 0, 0.5, 1])
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
    figure.savefig(dossier / "profil_solution.pdf")
    plt.close(figure)


# ---------------------------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------------------------

def executer_partie_1(dossier):
    controler_partie_1()
    lignes = etudier_differences_finies()
    for ligne in lignes:
        print(f"M={ligne['interieurs']:5d}  dx={ligne['pas_espace']:.6f}"
              f"  erreur u={ligne['erreur_u']:.2e}  erreur w={ligne['erreur_w']:.3e}"
              f"  dx^2/3={ligne['erreur_w_predite']:.3e}", flush=True)
    enregistrer_tableau(dossier / "differences_finies.csv", lignes)
    tracer_solutions_differences_finies(dossier)
    tracer_differences_finies(dossier, lignes)


def executer_partie_2(dossier, trajectoires, graine_principale):
    controler_partie_2()
    configurations = [(0.0, pas) for pas in PAS_ETUDIES]
    configurations += [(depart, PAS_PROFIL) for depart in DEPARTS_PROFIL if depart != 0]
    # Une graine par configuration, plus une pour les trajectoires illustratives.
    graines = np.random.SeedSequence(graine_principale).spawn(len(configurations) + 1)
    mesures, echantillons = {}, {}
    for (depart, pas), graine in zip(configurations, graines):
        ligne, temps_grille, temps_pont = comparer_methodes(depart, pas, trajectoires, graine)
        mesures[depart, pas] = ligne
        if depart == 0 and pas in (PAS_PROFIL, PAS_LOI):
            echantillons[pas] = (temps_grille, temps_pont)
        print(f"x={depart:5.2f}  h={pas:6.3f}  grille={ligne['moyenne_grille']:.5f}"
              f"  pont={ligne['moyenne_pont']:.5f}", flush=True)
    lignes_pas = [mesures[0, pas] for pas in PAS_ETUDIES]
    lignes_profil = [mesures[depart, PAS_PROFIL] for depart in DEPARTS_PROFIL]
    enregistrer_tableau(dossier / "resultats_pas.csv", lignes_pas)
    enregistrer_tableau(dossier / "resultats_positions.csv", lignes_profil)
    durees = tracer_trajectoires(dossier, graines[-1])
    print("Durées des trajectoires illustratives :", " ".join(f"{d:.3f}" for d in durees))
    tracer_excursion(dossier)
    tracer_probabilite_franchissement(dossier)
    tracer_biais(dossier, lignes_pas)
    tracer_depassement(dossier, lignes_pas)
    tracer_loi_sortie(dossier, *echantillons[PAS_LOI], PAS_LOI)
    tracer_moyennes_cumulees(dossier, *echantillons[PAS_PROFIL], PAS_PROFIL)
    tracer_profil(dossier, lignes_profil)


def executer():
    options = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--partie", choices=("1", "2", "toutes"), default="toutes",
                         help="1 : différences finies ; 2 : Monte Carlo ; toutes (défaut).")
    options.add_argument("--trajectoires", type=int, default=100_000,
                         help="Nombre de trajectoires indépendantes par configuration.")
    options.add_argument("--graine", type=int, default=2026, help="Graine principale.")
    options.add_argument("--dossier", type=Path, default=DOSSIER_PAR_DEFAUT,
                         help="Dossier des tableaux CSV et des figures PDF.")
    choix = options.parse_args()
    if choix.trajectoires < 2 or choix.graine < 0:
        options.error("Il faut au moins deux trajectoires et une graine positive ou nulle.")
    choix.dossier.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE_FIGURES)
    if choix.partie in ("1", "toutes"):
        executer_partie_1(choix.dossier)
    if choix.partie in ("2", "toutes"):
        executer_partie_2(choix.dossier, choix.trajectoires, choix.graine)
    print(f"Résultats écrits dans {choix.dossier}")


if __name__ == "__main__":
    executer()

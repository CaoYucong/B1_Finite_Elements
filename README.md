# B104 Finite Elements

Welcome to the code repository for the University of Oxford Department of
Engineering Science **B104 Finite Elements** lectures. This repository contains
the example files (as well as a copy of the slides): it shows how finite-element ideas
are translated into working simulations using Python and FEniCSx.

The repository contains:

- `1_Thermal.py` to `4_Fluids.py`: complete, runnable examples corresponding
  to the thermal, chemical, mechanical, and fluid lectures;
- `5_Electric.py`: the student exercise, which develops a coupled electrical
  conduction and Joule-heating simulation;
- `Slides/`: the accompanying lecture slides; and
- supporting files that create meshes and finite-element spaces, solve the
  equations, and produce plots in the `Figures` folder.

The examples are intended to be read alongside the lectures. They illustrate
the common steps in a finite-element simulation: defining a model and boundary
conditions, selecting finite-element spaces, assembling and solving the
equations, and visualising the result. You should run and explore the examples
before completing the student exercise.

The code uses Python and FEniCSx, which we will run in Linux through Windows
Subsystem for Linux (WSL). This guide assumes no previous experience of WSL,
Linux terminals, Python environments, or Conda.

You only need to complete the installation once. Afterwards, the **Every time
you work** section below is all you need.

## Changes

**30 November 2026: applied current in the assignment.** The description of
the electric boundary condition in `Slides/Assignment.pdf` has been corrected:

- **Direction:** the condition on the left edge now reads
  i_ext = σ∇V·**n**, with **n** the outward normal. The current therefore
  enters the domain through the left edge, giving a positive potential on the
  left pad. The previous version, i_ext = −σ∇V·**n**, described current
  leaving the domain.
- **Magnitude:** the applied current is now given as a total current
  I_ext = 10³ A/m (per metre depth), so the current density on the left edge
  is i_ext = I_ext/H ≈ 6.67 × 10⁴ A/m², as used in `5_Electric.py`. The
  previous version gave i_ext = 10³ A/m² as the current density.

For the 2026/2027 year, both the original and the corrected interpretations
are considered correct. Please state clearly in your report which sign
convention and which current value you used.

## A note on terminals and commands

Commands in shaded boxes are to be typed into a terminal, then run by pressing
Enter. A line starting with `#` is a comment: do not type it. Text in angle
brackets, such as `<your-Windows-username>`, is a value you replace; do not
type the angle brackets.

Use the **Ubuntu** terminal for all commands after the WSL installation step.
Do not run the Linux or `conda` commands in Windows PowerShell.

## 1. Install WSL and Ubuntu

1. On Windows, open the Start menu, search for **PowerShell**, right-click it,
   and choose **Run as administrator**.
2. Type the following command and press Enter:

   ```powershell
   wsl --install -d Ubuntu
   ```
   This installs both WSL and Ubuntu within windows.

3. Restart Windows when prompted.
4. Open **Ubuntu** from the Start menu. On its first launch, it will ask you
   to choose a Linux username and password. These are separate from your
   Windows login. Keep the password somewhere safe. (nothing appears while you
   type a Linux password, which is normal. It is still registered).

If `wsl --install` reports a problem, use the [Microsoft WSL installation
guide](https://learn.microsoft.com/windows/wsl/install). The command installs
Ubuntu and WSL 2 on current versions of Windows.

## 2. Install the required packages

Within ubuntu: First install Git (for downloading the course files) and `wget` (for
downloading Miniconda). In Ubuntu, run:

```bash
sudo apt update
sudo apt install git wget
```

When Ubuntu asks for your password after `sudo`, type the Linux password you
created in step 1 and press Enter. Nothing appears while you type it; this is
normal.

Next, install Miniconda. Conda manages a self-contained Python installation
for this course, so it does not affect packages already installed in Ubuntu
under WSL. Run:

```bash
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

The installer will ask several questions. Press Enter to accept the default
installation location (`/home/<your-Linux-username>/miniconda3`) and answer
`yes` when it asks whether to initialise conda. When it finishes, close Ubuntu
and open it again. Confirm that conda is available:

```bash
conda --version
```

## 3. Download the course folder with Git

All finite element files will need to be in linux before running, for
this reason, we will use git to download them.

Git is a tool for downloading the course files and receiving later updates.
Run the following commands in Ubuntu:

```bash
cd ~
git clone https://github.com/T-Hageman/B1_Finite_Elements.git B1_FEM
cd ~/B1_FEM
```

`~` means your Linux home folder, and `cd` means “change directory”. Thus, 
the above command changes your terminal to be in the home folder, then 
copies the finite element example files from git to a new folder B1_FEM
and finally switches to this newly created folder. Check that the download 
worked by listing all files in the current folder:

```bash
ls
```

You should see `environment.yml`, `1_Thermal.py`, and this `README.md` (among other files).

## 4. Create the B1 Python environment

Return to the course folder and run:

```bash
cd ~/B1_FEM
conda env create -f environment.yml
```

This downloads Python, FEniCSx, and the other required packages. It can take
several minutes, as this installs a stand-alone environment. 

When it completes, activate the environment:

```bash
conda activate B1_FEM
```

The start of your prompt should now include `(B1_FEM)`. That is confirmation
that you are using the course Python environment.

## 5. Test the installation

Still in the course folder and with `(B1_FEM)` visible in the prompt, run:

```bash
python 1_Thermal.py
```

The first example should finish without an error and create a `Figures` folder
containing plots. You can then run the other lecture examples in the same way:

```bash
python 2_Chemical.py
python 3_Mechanical.py
python 4_Fluids.py
```

## Every time you work

Open Ubuntu, then run these commands before running or editing the code:

```bash
cd ~/B1_FEM
conda activate B1_FEM
```

For example, after completing the exercise:

```bash
python 5_Electric.py
```

To leave the Python environment when you have finished, use `conda deactivate`.
Closing the Ubuntu terminal also ends the session safely.

## Editing the files (optional but recommended)

You may edit Python files with any text editor. [Visual Studio
Code](https://code.visualstudio.com/) is a convenient option:

1. Install VS Code on Windows and add its **WSL** extension. You can directly 
    connect to WSL from within a windows VS code instance by selecting the 
    `connect remote` button (bottom-left), and then selecting WSL.
2. Once connected to WSL, select the folder which has the example files.
3. VS Code will open the folder in WSL. Use its built-in terminal for the
   `conda activate B1_FEM` and `python ...` commands above. You can also
   set `B1_FEM` as the default environment for this folder, by using 
   ctrl+shift+p -> select python interpreter -> B1_FEM.

## If something goes wrong

- **`conda: command not found`** — close Ubuntu completely and open it again.
  If that does not help, repeat the Miniconda installation and choose `yes` for
  conda initialisation.
- **`EnvironmentNameNotFound: B1_FEM`** — you have not yet completed step 4,
  or you ran it from the wrong folder. Run `cd ~/B1_FEM` and then
  `conda env create -f environment.yml`.
- **`ModuleNotFoundError` or a message about missing FEniCSx** — check that
  `(B1_FEM)` appears at the start of the prompt. If it does not, run
  `conda activate B1_FEM`.
- **You cannot find the project folder** — run `pwd` to print the current
  folder and `ls` to list its contents. `cd ~` always returns you to your Linux
  home folder.

If you run into other issues, please attend the lab sessions, send me an e-mail with the
error message you are getting and what you already tried, or come by my office (OERC-229).

## Copyright and licences

The Python source code in this repository is licensed under the MIT License;
see [LICENSE](LICENSE). Students may download and retain copies of the
lecture slides for their own educational use, but may not modify or
redistribute them without prior written permission; see
[SLIDES_LICENSE.md](SLIDES_LICENSE.md). Third-party material remains subject
to its original copyright and licence terms.

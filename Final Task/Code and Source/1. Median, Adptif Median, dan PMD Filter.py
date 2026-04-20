import numpy as np
import cv2
import statistics as st
images=[cv2.imread('apple 1.jpg'),cv2.imread('apple 2.jpg')]
ZZ_list=[]
GRAY=[]
ADAPT=[]
DIFF=[]
# Program Median Filter
for x in range (len(images)):
    gray = cv2.cvtColor(images[x], cv2.COLOR_BGR2GRAY)
    GRAY.append(gray)
    br = len(images[x][:, :, 0])
    kl = len(images[x][0, :, 0])
    ZZ = np.zeros([br, kl])
    h = 1 / 25 * np.ones([br, kl])
    print(h)
    for i in range(br - 5):  # i=2:br-3
        I = i + 2
        for j in range(kl - 5):  # j=2:kl-3
            J = i + 1
            LL = np.zeros(25)
            m = 0
            for k in range(5):  # k=2:-2:2
                K = 2 - k
                for l in range(5):
                    L = 2 - l
                    LL[m] = gray[i + K, j + L]
                    m += 1
            LL = np.sort(LL)
            Med = st.median(LL)
            ZZ[i, j] = Med
    ZZ_list.append(ZZ)
# fungsi adaptive filter
def adaptive_median_filter(image):
    br, kl = len(image), len(image[0])
    ZZ = np.copy(image)

    for i in range(2, br-2):
        for j in range(2, kl-2):
            Sxy = image[i-2:i+3, j-2:j+3]  # Window 5x5
            zmin = np.min(Sxy)
            zmax = np.max(Sxy)
            zmed = np.median(Sxy)
            zxy = image[i, j]

            A1 = zmed - zmin
            A2 = zmed - zmax

            if A1 > 0 and A2 < 0:
                B1 = zxy - zmin
                B2 = zxy - zmax
                if not (B1 > 0 and B2 < 0):
                    ZZ[i, j] = zmed
            else:
                ZZ[i, j] = zmed

    return np.uint8(ZZ)
for x in range(len(images)):
    gray = cv2.cvtColor(images[x], cv2.COLOR_BGR2GRAY)
    # Parameter PMD
    num_iter = 15  # Jumlah iterasi
    delta_t = 1/20  # Langkah waktu
    kappa = 200  # Parameter kontrol gradien
    option = 1  # Opsi fungsi diffusivity: 1=Exponential, 2=Quadratic
    # Ukuran citra
    br, kl = gray.shape
    diff_im = gray.astype(np.float32)  # Ubah ke float32 untuk akurasi
    # Filter Finite Differences
    hN = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 0]], dtype="int")
    hS = np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], dtype="int")
    hE = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype="int")
    hW = np.array([[0, 0, 0], [1, -1, 0], [0, 0, 0]], dtype="int")
    hNE = np.array([[0, 0, 1], [0, -1, 0], [0, 0, 0]], dtype="int")
    hSE = np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]], dtype="int")
    hSW = np.array([[0, 0, 0], [0, -1, 0], [1, 0, 0]], dtype="int")
    hNW = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype="int")
    # Perulangan iterasi difusi
    for t in range(num_iter):
        nablaN = cv2.filter2D(diff_im, -1, hN)
        nablaS = cv2.filter2D(diff_im, -1, hS)
        nablaW = cv2.filter2D(diff_im, -1, hW)
        nablaE = cv2.filter2D(diff_im, -1, hE)
        nablaNE = cv2.filter2D(diff_im, -1, hNE)
        nablaSE = cv2.filter2D(diff_im, -1, hSE)
        nablaSW = cv2.filter2D(diff_im, -1, hSW)
        nablaNW = cv2.filter2D(diff_im, -1, hNW)
        # Hitung fungsi diffusivity
        if option == 1:
            cN = np.exp(-(nablaN / kappa) ** 2)
            cS = np.exp(-(nablaS / kappa) ** 2)
            cW = np.exp(-(nablaW / kappa) ** 2)
            cE = np.exp(-(nablaE / kappa) ** 2)
            cNE = np.exp(-(nablaNE / kappa) ** 2)
            cSE = np.exp(-(nablaSE / kappa) ** 2)
            cSW = np.exp(-(nablaSW / kappa) ** 2)
            cNW = np.exp(-(nablaNW / kappa) ** 2)
        else:
            cN = 1 / (1 + (nablaN / kappa) ** 2)
            cS = 1 / (1 + (nablaS / kappa) ** 2)
            cW = 1 / (1 + (nablaW / kappa) ** 2)
            cE = 1 / (1 + (nablaE / kappa) ** 2)
            cNE = 1 / (1 + (nablaNE / kappa) ** 2)
            cSE = 1 / (1 + (nablaSE / kappa) ** 2)
            cSW = 1 / (1 + (nablaSW / kappa) ** 2)
            cNW = 1 / (1 + (nablaNW / kappa) ** 2)

        # Update nilai difusi
        diff_im += delta_t * (
                (cN * nablaN + cS * nablaS) +
                (cW * nablaW + cE * nablaE) +
                (cNE * nablaNE + cSE * nablaSE + cSW * nablaSW + cNW * nablaNW)
        )

    # Konversi hasil ke uint8
    diff_im = np.uint8(diff_im)
    DIFF.append(diff_im)
# simpan hasil citra adapt
for q in range(len(images)):
    gray = cv2.cvtColor(images[q], cv2.COLOR_BGR2GRAY)
    adaptive_median = adaptive_median_filter(gray)
    ADAPT.append(adaptive_median)
# Menampilkan Hasil citra median, adapt, dan PMD
for y in range (len(images)):
    print("ZZ", ZZ_list[y])
    ZZ_uint8 = np.uint8(ZZ_list[y])
    print(ZZ_list)
    cv2.imshow(f'Citra Apple {y+1}', images[y])
    cv2.imshow(f'Citra Apple gray {y+1}', GRAY[y])
    cv2.imwrite(f'Citra Apple gray {y + 1}.jpg', GRAY[y])
    cv2.imshow(f'Median Filter {y+1}', ZZ_uint8)
    cv2.imwrite(f'Median Filter {y + 1}.jpg', ZZ_uint8)
    cv2.imshow(f'Adaptive Filter {y + 1}', ADAPT[y])
    cv2.imwrite(f'Adaptive Filter {y + 1}.jpg', ADAPT[y])
    cv2.imshow(f"PMD Filter {y + 1}", DIFF[y])
    cv2.imwrite(f"PMD Filter {y + 1}.jpg", DIFF[y])
cv2.waitKey(0)


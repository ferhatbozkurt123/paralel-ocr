#ifndef OCR_POSTPROCESSOR_H
#define OCR_POSTPROCESSOR_H

#include <string>
#include <vector>
#include <map>
#include <memory>

/**
 * @struct BKNode
 * @brief BK-Tree (Burkhard-Keller Ağacı) içindeki her bir düğümü temsil eder.
 * BK-Tree, metrik uzayda hızlı edit mesafesi (Levenshtein) araması için kullanılır.
 */
struct BKNode {
    std::string word;
    std::map<int, std::shared_ptr<BKNode>> children;

    BKNode(const std::string& w) : word(w) {}
};

/**
 * @class BKTree
 * @brief Levenshtein mesafesi kullanarak benzer kelimeleri 
 * hızlıca sorgulayan metrik ağaç yapısı.
 */
class BKTree {
public:
    BKTree();
    void insert(const std::string& word);
    std::vector<std::string> search(const std::string& query, int maxDistance);

    /**
     * @brief İki kelime arasındaki minimum edit (düzenleme) mesafesini hesaplar.
     */
    static int levenshteinDistance(const std::string& s1, const std::string& s2);

private:
    void insertHelper(std::shared_ptr<BKNode>& node, const std::string& word);
    void searchHelper(const std::shared_ptr<BKNode>& node, const std::string& query, int maxDistance, std::vector<std::string>& results);

    std::shared_ptr<BKNode> root;
};

/**
 * @class OcrPostprocessor
 * @brief OCR çıktılarının dil modellemesi ve sözlük tabanlı düzeltmeler
 * ile doğruluğunu artıran art-işlemci (post-processor) sınıfı.
 */
class OcrPostprocessor {
public:
    OcrPostprocessor();
    
    /**
     * @brief Sözlüğe yeni kelime ekler.
     */
    void addWordToDictionary(const std::string& word);

    /**
     * @brief Tanınan kelimedeki olası karakter hatalarını BK-Tree
     * sözlüğü üzerinden Levenshtein araması ile düzeltir.
     */
    std::string correctWord(const std::string& rawWord, int maxTolerance = 2);

    /**
     * @brief Varsayılan akademik kelimeleri sözlüğe yükler (Isınma turu).
     */
    void loadAcademicDictionary();

private:
    BKTree dictionaryTree;
};

#endif // OCR_POSTPROCESSOR_H

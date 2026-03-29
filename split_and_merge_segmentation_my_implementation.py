# https://www.youtube.com/shorts/Gi3ZcH7g_9c
# https://www.vecteezy.com/video/1787298-four-steel-barrel-balls-moving-on-white-surface-in-different-paths-in-4k
import cv2 as cv
import sys
import numpy as np
import math
import copy
import heapq
from tqdm import tqdm


class DisjointUnionSet:
    def __init__(self, size):
        self.parent = [i for i in range(size)]
        self.rank = [0] * size

    def find_set(self, v):
        # Path compression: aggiorna il genitore verso la radice
        if v != self.parent[v]:
            self.parent[v] = self.find_set(self.parent[v])
        return self.parent[v]

    def union_sets(self, a, b):
        root_a = self.find_set(a)
        root_b = self.find_set(b)

        if root_a == root_b:
            return  # già nella stessa regione

        # Union by rank: metti il più piccolo sotto il più grande
        if self.rank[root_a] < self.rank[root_b]:
            self.parent[root_a] = root_b
        else:
            self.parent[root_b] = root_a
            if self.rank[root_a] == self.rank[root_b]:
                self.rank[root_a] += 1


class RAG():
    def __init__(self, quadtree):
        self.all_leaf = quadtree.get_all_leaf()
        self.num_vertex = len(self.all_leaf)
        self.heap_cost = []
        self.adj_list = {i: set() for i in range(self.num_vertex)}
        self.disjoint_region = DisjointUnionSet(self.num_vertex)
        self.map_leaf_to_id = [0] * self.num_vertex
        for i in tqdm(range(self.num_vertex), desc="Building RAG..."):
            cur_leaf = self.all_leaf[i]
            for j in range(i+1, self.num_vertex):
                if cur_leaf.is_near_to(self.all_leaf[j]):
                    w, _, _ = self.compute_homogeneity_of_two_region(i, j)
                    heapq.heappush(self.heap_cost, (w, i, j))
                    self.adj_list[i].add(j)
                    self.adj_list[j].add(i)
                    
    def compute_homogeneity_of_two_region(self, Ri, Rj):
        n1 = self.all_leaf[Ri].n_pixel
        n2 = self.all_leaf[Rj].n_pixel
        total_pixel = n1 + n2
        mu = (n1 * self.all_leaf[Ri].mu + n2 * self.all_leaf[Rj].mu) / total_pixel
        var = (n1 * self.all_leaf[Ri].var + n2 * self.all_leaf[Rj].var + n1 * (self.all_leaf[Ri].mu - mu)**2 + n2 * (self.all_leaf[Rj].mu - mu)**2) / total_pixel
        return var, mu, total_pixel
        
        
    def update_and_compute_homogeneity_of_two_region(self, Ri, Rj):
        var, mu, total_pixel = self.compute_homogeneity_of_two_region(Ri, Rj)
        self.all_leaf[Ri].mu = mu
        self.all_leaf[Ri].var = var
        self.all_leaf[Ri].n_pixel = total_pixel
        return var, mu, total_pixel
        
    def run_merge_procedure(self, f):
        pbar = tqdm(desc="Merging regions... ", unit="merge")
        min_cost, Ri, Rj = heapq.heappop(self.heap_cost)
        
        while len(self.heap_cost) > 0 and min_cost < f:
            if self.disjoint_region.find_set(Ri) == self.disjoint_region.find_set(Rj):
                min_cost, Ri, Rj = heapq.heappop(self.heap_cost)
                continue
                
            pbar.update(1)
            
            self.disjoint_region.union_sets(Ri, Rj)
            self.adj_list[Ri] = self.adj_list[Ri].union(self.adj_list[Rj])
            self.adj_list[Ri].discard(Rj)
            self.adj_list[Rj] = set()
            self.update_and_compute_homogeneity_of_two_region(Ri, Rj)

            for j in self.adj_list[Ri]:
                if j != Rj:
                    w, _, _ = self.compute_homogeneity_of_two_region(Ri, j)
                    heapq.heappush(self.heap_cost, (w, Ri, j))
            
            min_cost, Ri, Rj = heapq.heappop(self.heap_cost)
            
        pbar.close()
        
        for i in range(0, self.num_vertex):
            self.map_leaf_to_id[i] = self.disjoint_region.find_set(i)
    
    def show_merged_image(self, height, width):
        blank_img = np.zeros((height, width), np.uint8)
        for i in range(self.num_vertex):
            leaf = self.all_leaf[i]
            region_id = self.map_leaf_to_id[i]
            gray_value = int(self.all_leaf[region_id].mu)
            cv.rectangle(blank_img, 
                          (leaf.x, leaf.y), 
                          (leaf.x + leaf.size_along_x, leaf.y + leaf.size_along_y), 
                          gray_value, 
                          -1)  # -1 riempie il rettangolo
        cv.imshow('Segmented Image (Gray)', blank_img)
        cv.waitKey(0)
        cv.destroyAllWindows()



"""
|--------------|--------------|
|__firstRegion_|_secondRegion_|
|--------------|--------------|
|__thirdRegion_|_fourthRegion_|
|--------------|--------------|
"""
class QuadNode():

    def __init__(self, gray_img, x, y, size_along_x, size_along_y, global_mean, f):
        self.gray_img = gray_img
        self.global_mean = global_mean
        self.x = x
        self.y = y
        self.f = f
        self.mu = 0
        self.var = 0
        self.size_along_x = size_along_x
        self.size_along_y = size_along_y
        self.n_pixel = size_along_x * size_along_y
        self.first_child_region = None
        self.second_child_region = None
        self.third_child_region = None
        self.fourth_child_region = None
    
    def __str__(self, indent=0):
        return "That's a QuadNode"
    
    def shallow_copy(self):
        return copy.copy(self)
        
    def is_on_the_left_of(self, quadNode):
        if self.y < quadNode.y:
            return True
        return False
        
    def is_above_of(self, quadNode):
        if self.x < quadNode.x:
            return True
        return False
        
    def is_near_to(self, node):
        left_node, right_node = self, node
        if not self.is_on_the_left_of(node):
            left_node, right_node = node, self
        if right_node.x - left_node.x+left_node.size_along_x == 1:
            return True
        
        bottom_node, upper_node = self, node
        if not self.is_above_of(node):
            bottom_node, upper_node = node, self
        if bottom_node.y - upper_node.y+upper_node.size_along_y == 1:
            return True
        return False
    
    def is_leaf(self):
        return self.first_child_region is None and self.second_child_region is None and self.third_child_region is None and self.fourth_child_region is None
        
    def get_all_leaf(self):
        if self.is_leaf():
            return [self.shallow_copy()]
        
        if self.first_child_region is not None:
            a = self.first_child_region.get_all_leaf()
        
        if self.second_child_region is not None:
            b = self.second_child_region.get_all_leaf()
        
        if self.third_child_region is not None:
            c = self.third_child_region.get_all_leaf()

        if self.fourth_child_region is not None:
            d = self.fourth_child_region.get_all_leaf()
        
        return a + b + c + d
    
    def get_splitted_image_wrapper(self, img):
        x, y, size_along_x, size_along_y, _ = self.get_node_info()
        
        if self.is_leaf():
            cv.rectangle(img, (x, y), (x+size_along_x, y+size_along_y), (0, 0, 0), 1)
            return
        
        if self.first_child_region is not None:
            self.first_child_region.get_splitted_image_wrapper(img)
        
        if self.second_child_region is not None:
            self.second_child_region.get_splitted_image_wrapper(img)
        
        if self.third_child_region is not None:
            self.third_child_region.get_splitted_image_wrapper(img)
        
        if self.fourth_child_region is not None:
            self.fourth_child_region.get_splitted_image_wrapper(img)
        
    def show_splitted_image(self):
        img_copy = self.gray_img.copy()
        gray_image = np.full((self.size_along_y, self.size_along_x), 255, dtype=np.uint8)
        self.get_splitted_image_wrapper(gray_image)
        self.get_splitted_image_wrapper(img_copy)
        cv.imshow('Blank Image Splitting', gray_image)
        cv.imshow('On Image Splitting', img_copy)
        cv.waitKey(0)
    
    def get_node_info(self):
        return (self.x, self.y, self.size_along_x, self.size_along_y, self.f)
        
    def is_homogeneity_criterion_satisfied(self):
        x, y, size_along_x, size_along_y, f = self.get_node_info()
        flag = False
        
        k = 0
        
        self.mu = np.mean(self.gray_img[y:y+size_along_y, x:x+size_along_x])
        self.var = np.var(self.gray_img[y:y+size_along_y, x:x+size_along_x])
        # std = np.std(self.gray_img[y:y+size_along_y, x:x+size_along_x])
        
        #print("mu: ", mu)
        #print("var: ", var)
        
        # first condition
        if self.var < f:
            flag = True
        
        print("self.var: ", self.var)
        # second condition
        #if self.mu > self.global_mean:
        #    flag = True
        
        # third condition
        #if np.max(self.gray_img[y:y+size_along_y, x:x+size_along_x]) - np.min(self.gray_img[y:y+size_along_y, x:x+size_along_x]) < f:
        #    flag = True
        
        return flag
    
    def run_split_procedure_wrapper(self, split_pbar):
        x, y, size_along_x, size_along_y, f = self.get_node_info()
        
        if self.is_homogeneity_criterion_satisfied():
            split_pbar.update(1)
            return None
        
        # print("x: ", x)
        # print("y: ", y)
        # print("x+size_along_x: ", x+size_along_x)
        # print("y+size_along_y: ", y+size_along_y)
        
        rx = 0
        ry = 0
        if size_along_x % 2 != 0:
            rx = 1
        if size_along_y % 2 != 0:
            ry = 1
        
        if size_along_x//2 > 0 and size_along_y//2 > 0:
            self.first_child_region = QuadNode(
                self.gray_img, 
                x,
                y,
                size_along_x//2,
                size_along_y//2,
                self.global_mean,
                self.f
            )
            self.first_child_region.run_split_procedure_wrapper(split_pbar)

            self.second_child_region = QuadNode(
                self.gray_img, 
                x,
                y+size_along_y//2,
                size_along_x//2,
                size_along_y//2 + ry,
                self.global_mean,
                self.f
            )
            self.second_child_region.run_split_procedure_wrapper(split_pbar)
            
            self.third_child_region = QuadNode(
                self.gray_img, 
                x+size_along_x//2,
                y,
                size_along_x//2 + rx,
                size_along_y//2,
                self.global_mean,
                self.f
            )
            self.third_child_region.run_split_procedure_wrapper(split_pbar)
            
            self.fourth_child_region = QuadNode(
                self.gray_img, 
                x+size_along_x//2,
                y+size_along_y//2,
                size_along_x//2 + rx,
                size_along_y//2 + ry,
                self.global_mean,
                self.f
            )
            self.fourth_child_region.run_split_procedure_wrapper(split_pbar)
            
        return None
        
    def run_split_procedure(self):
        split_pbar = tqdm(desc="Splitting quadtree... ", unit="node")
        self.run_split_procedure_wrapper(split_pbar)
        split_pbar.close()

if __name__ == "__main__":
    file_name = input("input file name: ")
    img = cv.imread(cv.samples.findFile(file_name))
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    assert img is not None, "file could not be read, check with os.path.exists()"
    
    f_split = 325 
    f_merge = 10
    row, col, chan = img.shape
    quadtree = QuadNode(gray_img, 0, 0, col, row, np.mean(gray_img), f_split) 
    
    quadtree.run_split_procedure()
    quadtree.show_splitted_image()
    rag = RAG(quadtree)
    rag.run_merge_procedure(f_merge)
    rag.show_merged_image(row, col)
    
    # cv.imshow("Segmented image", seg_img)
    # k = cv.waitKey(0)

enum TrashEdit<ID> {

    case trash(ID)
    case restore(ID)
    case deleteForever(ID)
    case emptyTrash

}
